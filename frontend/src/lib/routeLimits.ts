// What a route refuses, in the core's own words (Z-177, Z-178; the LoRA gate is Z-179 item 4).
//
// The native and hybrid routes share one validator pair - `validate_two_stage_job` (the LTX and generic
// two-stage path) and `validate_h3_job` (the MiniMax H3 path). Both refuse any camera move other than "static"
// (a route that publishes `camera_motion` never lets one reach them: the gateway has put the move into the prompt's words, M1-048);
// only the two-stage path refuses a LoRA list *conditionally*, because Z-179 item 4 taught it to apply the
// adapters a job names on the one family whose adapter naming is ported. The refusals are *failures*, not silent
// drops: the job stops at the core, after the queue wait, with the sentence as its error.
//
//     "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route"   ipc_engine.cpp:479
//     "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route"  ipc_engine.cpp:538
//     "the camera move '<id>' is not defined by this route (only 'static': the staged text carries no move)"
//                                                                                       ipc_engine.cpp:486, :561
//
// The LoRA list is gated on `takes_adapters = models::adapter_naming_known(family)` (`ipc_engine.cpp:475`), and
// that predicate is exactly one family: `canonical_family(family) == "ltx25_distilled"`
// (`native/models/src/adapter_binding.cpp:150`, alias `ltx2_5_distilled` in `manifest.cpp:612`). On that family
// the list reaches `check_family_adapters` (`:651`), which binds each file to the transformer at the door. Every
// other core family - both H3 routes unconditionally, `ltx25_uncensored` and the rest by the same gate - still
// refuses it. The hybrid mode is not a separate answer: `ltx25_distilled` runs `mode: "hybrid"` (a historical label in
// `native_routes.json`; every stage runs on the core), and the gateway forwards the stack into the spec.
//
// There is no Python worker route any more (the Python engine left on 2026-12-20). A `legacy` decision is a job
// that is not runnable: the dispatch fails it with the reason (routing.py, the module docstring). So an input a
// route does not take never runs somewhere else; the notes below say the gateway refuses the run. The names that
// still say "worker" (`workerRunNote`, `workerRouteNote`, `cameraWorkerNote`, `workerSamplingNote`,
// `routeMovesImagesToWorker`, the `*_TO_WORKER_NOTE` constants and `RackFrameNote.where`'s `"worker"`) keep their
// old names so the panels and the probes that read them stay put.
//
// This module exists so the two panels that must warn (the LoRA drawer, the camera pills) ask one predicate
// instead of each carrying its own copy of "mode !== legacy". `probe_camera_motion.mjs` and
// `probe_lora_drawer.mjs` both pin the sentences to `native/core/src/ipc_engine.cpp`, so the day a route accepts
// either field the probes fail and the warnings have to go rather than outliving their reason.
import type { ModelRoute } from "@/types/zethus";

/** True when the job is rendered by the core (native or hybrid), i.e. by the validators above. */
export function routeIsCore(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  if (route === null || route === undefined) return false;
  return route.mode === "native" || route.mode === "hybrid";
}

/**
 * The families whose core route applies the adapters a job names, i.e. `adapter_naming_known`
 * (`native/models/src/adapter_binding.cpp:150`) plus the alias `canonical_family` folds onto it
 * (`native/models/src/manifest.cpp:612`). Exactly one family today, and the set is deliberately an allow-list:
 * a family this build has never heard of is refused, which is what the core does with it too.
 */
export const LORA_TAKING_FAMILIES: ReadonlySet<string> = new Set([
  "ltx25_distilled", "ltx2_5_distilled", "ltx25_uncensored", "ltx23_distilled", "ltx23_uncensored", "sulphur", "wan22",
  "h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fasth3_omni_w4a8",
  // The six native 2D DiT families (stage D): the core's adapter_naming_known is the same list.
  "qwen21_base", "qwen21_turbo", "qwen21_noctq", "krea_noct", "krea2_turbo", "krea2_raw",
]);

/**
 * True when a non-empty LoRA stack would fail the job. A route the gateway did not publish makes no claim.
 *
 * `family` is the checkpoint's engine family, and it decides the answer on a core route: the core refuses the
 * list for every family whose adapter naming is not ported, and applies it for `ltx25_distilled`. Omit it and
 * the answer is "refused" - the conservative side, because a caller that has not named the family cannot know
 * the core will take the stack. That is also why the Z-177 warning was wrong: it asked about the route alone,
 * and a route is not what the core reads.
 */
export function routeRefusesLoras(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family?: string | null
): boolean {
  if (!routeIsCore(route)) return false;
  if (family === null || family === undefined || family === "") return true;
  return !LORA_TAKING_FAMILIES.has(family);
}

/**
 * The families whose native/hybrid route executes camera motion natively by folding motion
 * tokens into the prompt text prior to text encoding (M1-060).
 */
export const CAMERA_MOTION_NATIVE_FAMILIES: ReadonlySet<string> = new Set([
  "h3_fl2va",
  "h3_fasth3_omni",
  "h3_fasth3_omni_w4a8",
  "h3_eros",
]);

/**
 * True when a camera move other than "static" would fail the job.
 *
 * Z-665 pin gap 2/2 (msg-513: the rule the guides and frames follow): a named family is not refused. The gateway makes
 * a job with a non-static move not runnable on every core route that takes none (`routing.py` `_refused_input`; both the
 * two-stage and the H3 orders carry `camera_motion`), and `cameraWorkerNote` says so; a route that takes the move has the
 * dispatch fold its words into the prompt (`engine_bridge.py` `fold_camera_move`). The pills show only while a still is
 * animated, which is never an image family (`kindOfModel`). Omit `family` and the answer is "refused", the conservative
 * side: a caller that has not named the family cannot tell which route takes the move.
 */
export function routeRefusesCameraMove(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family?: string | null
): boolean {
  if (!routeIsCore(route)) return false;
  return family === null || family === undefined || family === "";
}

/**
 * The note a run shows when its camera move makes the gateway refuse the job (Z-411's route to the Python worker is
 * gone: a move the route does not take is "not defined by this route", and the job is not started). Null when the move
 * is "static", the route takes it natively (H3 families via prompt folding), or the family is not named (then the
 * refusal stands and the pills say so). The function's name is the old one; nothing goes to a worker.
 */
export function cameraWorkerNote(
  route: Pick<ModelRoute, "mode" | "forced"> | null | undefined,
  family: string | null | undefined,
  move: string
): string | null {
  if (!routeIsCore(route) || family === null || family === undefined || family === "") return null;
  if (move === "" || move === "static") return null;
  // M1-060: H3 families take camera moves natively on core routes (motion tokens folded in staged text).
  if (CAMERA_MOTION_NATIVE_FAMILIES.has(family)) return null;
  // Forced native: the core refuses a camera move other than static (ipc_engine.cpp:716 two-stage, :867 H3), so the job fails.
  if (route?.forced === true) return `The core refuses the camera move '${move}' on this route, so the job will fail.`;
  return `The gateway refuses this run, so the job is not started: the camera move '${move}' is not defined by this checkpoint's route (it takes "static" only).`;
}

/** The core's sentence for a move it will not take, with the move's id in it (as the core writes it). */
export function cameraMoveRefusal(move: string): string {
  return `the camera move '${move}' is not defined by this route (only 'static': the staged text carries no move)`;
}

/** The core's sentence for a LoRA list. */
export const LORA_REFUSAL =
  "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route";

/**
 * The sampling values the core takes, and the refusals it answers with (Z-665 retired the Studio's pins to them: see
 * `coreRefusedSampling`). The core has no classifier-free guidance (one model call per step, the
 * guide fixed at 1.0) and it generates from the staged noise, so anything but these three is refused - in the
 * core's words: "cfg must be 1.0 for this route ... 0 takes the route's guide" (`ipc_engine.cpp:555`) and
 * "denoising_strength is not defined by this route" (`:558`).
 *
 * The negative prompt is the one that bites hardest: an empty string stages nothing, and a non-empty one is
 * encoded into `negative_text_hidden_states` (`engine_bridge.py:2384`) which `validate_h3_job` refuses at `:535`.
 * Every shipped style appends an avoidance clause (`composeStyledNegative`), so on an H3 checkpoint *picking any
 * style at all* used to make the job fail - not an edge case, the default path.
 */
/** The sampling values one run sends: the slider's guidance (null or 0 is the family's own), the denoise, the negative. */
export interface SamplingInRun {
  cfg: number | null | undefined;
  denoisingStrength: number | null | undefined;
  /** The composed negative the run sends (styles included); "" is an empty negative. */
  negative: string;
}

/**
 * The sampling values this run sends that a core route would refuse, as the core's own sentences (cfg, then the
 * denoise; the H3 negative first, as `validate_h3_job` checks it at `ipc_engine.cpp:541`).
 *
 * Z-665 (msg-512, the same rule as the guide and the frames): the Studio no longer pins these to the core's values
 * on a core route. The gateway reads cfg, denoising_strength and the negative (`routing.py` `job_inputs`), and a job
 * carrying one the core refuses is not runnable, with the reason named (the dispatch fails it). So the Studio sends
 * the owner's values, and this answers for the note that says the gateway refuses the run. Before this, a styled H3 job was sent native
 * with an empty negative, and the avoidance clause a style adds was dropped without a route reason.
 *
 * Returns [] off the core, and for the values the core takes: a guidance of 0 (the family's own) or 1.0, a denoise of
 * 0 or 1.0, and an empty negative. The negative is the H3 validator's alone (the two-stage validator has no negative
 * check, `ipc_engine.cpp:472-478`); with no family named it counts as refused, the conservative side.
 */
export function coreRefusedSampling(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family: string | null | undefined,
  run: SamplingInRun
): string[] {
  if (!routeIsCore(route)) return [];
  const out: string[] = [];
  const negativeRefused = run.negative !== "" && (family === null || family === undefined || family === "" || H3_VALIDATOR_FAMILIES.has(family));
  if (negativeRefused) out.push(NEGATIVE_REFUSAL);
  const cfg = run.cfg;
  if (cfg !== null && cfg !== undefined && cfg !== 0 && Math.abs(cfg - 1) > 1e-9) out.push(cfgRefusalFor(family));
  const denoise = run.denoisingStrength;
  const denoiseSupported =
    family !== null &&
    family !== undefined &&
    (family.startsWith("ltx") ||
      family === "sulphur" ||
      family.startsWith("h3") ||
      family.startsWith("qwen21") ||
      family.startsWith("krea") ||
      family.startsWith("wan"));
  if (!denoiseSupported && denoise !== null && denoise !== undefined && denoise !== 0 && Math.abs(denoise - 1) > 1e-9) {
    out.push(DENOISE_REFUSAL);
  }
  return out;
}

/** The note a run shows when the core would refuse part of its sampling: the core's sentences, and that the gateway refuses the job for them. */
export function workerSamplingNote(
  route: Pick<ModelRoute, "mode" | "forced"> | null | undefined,
  family: string | null | undefined,
  run: SamplingInRun
): string | null {
  const refused = coreRefusedSampling(route, family, run);
  if (refused.length === 0) return null;
  // Forced native: the core refuses these fields (cfg ipc_engine.cpp:642/861, denoise :701/864, negative :823), so the job fails.
  if (route?.forced === true) return `The core refuses this run's sampling on this route, so the job will fail: ${refused.map((s) => `${s}.`).join(" ")}`;
  return `The gateway refuses this run's sampling, so the job is not started: ${refused.map((s) => `${s}.`).join(" ")} Nothing is pinned.`;
}

/**
 * True when this checkpoint's run reads a guidance scale (owner msg-59/60: a control the model cannot use is not drawn).
 *
 * A core route has none (`coreFixedSampling`: one model call per step, the guide pinned at 1.0). Off a core route the
 * answer is the family's own recipe: `family_catalog` publishes `defaults.cfg` (`gen_defaults.guide_scale`) and a
 * family whose recipe runs at 1.0 - the distilled and few-step models - takes no real guidance whatever the slider says
 * (Wan 2.2 3.5, Sulphur 4.0, Qwen Image Base 4.0, Krea 2 RAW 3.5 do). A catalogue that has not named the family's
 * guidance makes no claim, so the control stays.
 */
export function takesGuidance(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  familyCfg: number | null | undefined
): boolean {
  if (routeIsCore(route)) return false;
  if (typeof familyCfg !== "number" || !Number.isFinite(familyCfg) || familyCfg <= 0) return true;
  return familyCfg > 1;
}

/**
 * True when this checkpoint reads a negative prompt: the negative is the unconditional half of classifier-free guidance,
 * so it does something exactly where `takesGuidance` is true. Where it is not the page draws no negative box, and the
 * run sends none - a text left in the store by another model, and the avoidance clause a style would add, stay behind
 * (`negativeInEffect` in the deck).
 */
export function takesNegativePrompt(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  familyCfg: number | null | undefined
): boolean {
  return takesGuidance(route, familyCfg);
}

/** Why a step count is not a setting: the model was built for one schedule, or the native engine has not been shown to take another. */
export type StepsFixedReason = "model" | "engine";

/**
 * Why the step count is the model's own and no other is taken, or null when the page may offer a count (owner msg-60/61: the Steps
 * row is locked where the count is fixed).
 *
 * "model": a distilled or turbo family was trained for one schedule. The catalogue's solver name says so for some
 * (`distilled_8_steps_ancestral`, `qwen21_turbo`) and the family's own name for the rest (FastH3 Omni, whose PDD heads were distilled
 * for exactly 8 steps; the Qwen and Krea turbo and noct builds). The native core's LTX routes hold locked sigma schedules and refuse any
 * other count too (`ipc_engine.cpp`: "steps N contradicts the family's locked schedules"; "its PDD heads were distilled for exactly N steps").
 *
 * "engine": every other model on a native or hybrid route. The core's H3 loop reads `spec.steps` (`pjob.steps = spec.steps != 0 ? ... `), but
 * no run on this card has shown a count other than the recipe's being honoured, so the row stays locked on every core route until one has (the
 * promise made to the owner with his msg-61 picks). The old worker takes a count of its own: Wan 2.2, and a base family routed there.
 *
 * Exemption - the six native 2D DiT families (`qwen21_*`, `krea*`): their core validator
 * (`validate_dit2d_job` -> `dit2d::plan`) honours ANY count the request names
 * (`out.steps = request.steps == 0 ? spec->steps : request.steps`), turbo/noct builds
 * included - the name regex above locked them by mistake and the owner's slider was
 * silently ignored (2026-12-12). They are exempt before either regex runs.
 */
/**
 * dit2d still families take an arbitrary step count: the core's plan() defaults at 0 and honors any
 * positive count (`spec->steps` in dit2d.cpp), proven live 2026-12-13 (krea_noct receipts at 3/6/10/12
 * steps by denoise fraction of a 12-step ladder; all six dit2d families completed at steps=12). The
 * name regex below wrongly locked them ("always 8 steps" - the slider moved, showed the value, and
 * gateway.ts discarded it). Exempt them before both the solver and name checks.
 */
// qwen21_turbo is deliberately NOT here: its core route ignores the count entirely and runs the pinned
// 8-sigma distilled ladder (dit2d_pipeline.cpp ladder_for), so offering the slider would lie.
const DIT2D_FREE_STEP_FAMILIES: ReadonlySet<string> = new Set([
  "krea_noct", "krea2_turbo", "krea2_raw", "qwen21_base", "qwen21_noctq",
]);

export function stepsFixedReason(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family: string | null | undefined,
  solver: string | null | undefined
): StepsFixedReason | null {
  if (typeof family === "string" && DIT2D_FREE_STEP_FAMILIES.has(family)) return null;
  if (typeof solver === "string" && /distilled|turbo|pdd/i.test(solver)) return "model";
  if (typeof family === "string" && /(^|_)(distilled|turbo|omni|noct\w*)(_|$)/i.test(family)) return "model";
  if (!routeIsCore(route)) return null;
  return typeof family === "string" && family.startsWith("ltx") ? "model" : "engine";
}

/** True when the step count is not a setting for this model on this route (`stepsFixedReason` says why). */
export function stepsFixedByModel(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family: string | null | undefined,
  solver: string | null | undefined
): boolean {
  return stepsFixedReason(route, family, solver) !== null;
}

/** The core's sentence for a guide it will not take. */
export const CFG_REFUSAL =
  "cfg must be 1.0 for this route (no classifier-free guidance: one model call per step); 0 takes the route's guide";

/** The core's own sentence for the two-stage (LTX distilled) route (`ipc_engine.cpp:642`). */
export const CFG_REFUSAL_TWO_STAGE = "cfg must be 1.0 for the distilled route (its guide is fixed); 0 takes the route's guide";

/** The cfg sentence the core gives for this family: the H3 validator (`ipc_engine.cpp:861`) or the two-stage one (`:642`). */
export function cfgRefusalFor(family: string | null | undefined): string {
  return family && !H3_VALIDATOR_FAMILIES.has(family) ? CFG_REFUSAL_TWO_STAGE : CFG_REFUSAL;
}

/** The core's sentence for a partial denoise. */
export const DENOISE_REFUSAL =
  "denoising_strength is not defined by this route (it generates from the staged noise: 1.0, or 0 for unset)";

/** The core's sentence for negative conditioning. */
export const NEGATIVE_REFUSAL =
  "negative conditioning is not defined by this route (its guide is fixed at 1.0: one model call per step)";

/**
 * True when a control clip (the rack's guide frames) would fail the job.
 *
 * Both validators refuse `guide_frames`, alongside `mask` and `base_image`, in the same sentence that refuses
 * LoRAs: "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route"
 * (`native/core/src/ipc_engine.cpp:538`) and "conditioning inputs (images, guides, mask, LoRAs) are not defined by
 * this route" (`:479`). The rack's `GUIDE_FAMILIES` list is about which *family* reads a guide, which is a
 * different question from which *route* carries one. Z-411 (957039d2) made the route answer depend on the job:
 * `route_for` reads the request's inputs (`backend/app/engine/ipc/routing.py`, `_refused_input`), and no native entry
 * declares `guide_frames` as taken, so a job that carries a clip is not runnable, with the reason named.
 * The core's refusal is not reached (the dispatch fails the job first), so the Studio sends the clip and shows
 * `workerRouteNote` rather than stripping it (the Z-273 strip is retired for every named family).
 *
 * Omit `family` and the answer is "refused", the conservative side: a caller that has not named the family cannot
 * tell which checkpoint it is looking at.
 */
export function routeRefusesGuides(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family?: string | null
): boolean {
  if (!routeIsCore(route)) return false;
  return family === null || family === undefined || family === "";
}

/** The core's sentence for guide frames (the H3 validator's spelling, guides listed first). */
export const GUIDES_REFUSAL =
  "conditioning inputs (guides, mask, base image, LoRAs) are not defined by this route";

/**
 * The families the core sends to `validate_h3_job` (`native/core/src/ipc_engine.cpp:637-640`), and the only ones
 * whose core route conditions from a first and last frame. `is_h3_family` (`:101`) is exactly `h3_fl2va` plus
 * `is_fasth3_family`'s own family (`:99`); this is that set, written down, and `probe_route_limits.mjs` derives
 * it back out of the source so a third H3 family cannot be added without this list being updated.
 */
// Native still-image families whose core route takes a first frame (img2img): PH3/minimax via their pipelines,
// dit2d (Krea 2 + Qwen-Image 2.1) via the in-core VAE encode + ladder tail. Mirrors routing.py IMAGE_IMG2IMG_KINDS
// by family (dit2d kind) - without dit2d here the rack note wrongly claimed stills route to the Python worker.
export const IMAGE_START_FAMILIES: ReadonlySet<string> = new Set([
  "ph3_image", "minimax_h3_image", "minimax_h3_image_hybrid",
  "krea_noct", "krea2_turbo", "krea2_raw",
  "qwen21_base", "qwen21_turbo", "qwen21_noctq",
]);

export const H3_VALIDATOR_FAMILIES: ReadonlySet<string> = new Set([
  "h3_fl2va",
  "h3_fasth3_omni",
  "h3_eros",
  "h3_fl2va_w4a8",
  "h3_fasth3_omni_w4a8",
  "h3_ref2va_w4a8",
]);

/**
 * True when the core's validator refuses a first or last frame (`image_start` / `image_end`) on this route. What
 * then happens to the job is `routeFailsOnImages` (a forced native route: it fails) and `routeMovesImagesToWorker`
 * (every other route: the gateway makes it not runnable, Z-411; nothing runs on a Python worker).
 *
 * This is the one refusal that depends on *which* core validator runs, not on the route alone. The two-stage
 * validator refuses both frames with the guides: `spec.image_start || spec.image_end || spec.mask ||
 * spec.base_image || !spec.guide_frames.empty()` (`native/core/src/ipc_engine.cpp:447`). The H3 validator does
 * not - it takes both, provided the job carries the staged latent it conditions from
 * (`:528` first_frame_latent, `:531` end_frame_latent). Which one runs is decided by the family
 * (`:637-640`), so `ltx25_distilled` / `ltx25_uncensored` on the core refuse a frame and `h3_fl2va` takes one.
 *
 * The rack's `END_FAMILIES` is about which pipeline reads a frame, which is a different question from which
 * route carries one. Z-411 (957039d2) made the answer depend on the job, as it does for guides: a two-stage entry
 * declares no frame as taken (`accepts.kind: "two_stage"`, `native_routes.json`), so `route_for` makes a job with a
 * first or last frame not runnable, with the reason named, and the H3 entries (`h3_staged`) take both natively. A
 * frame therefore never dies at the core for a named family; the Studio sends it and shows `workerRouteNote`.
 *
 * Omit `family` and the answer is "refused", the conservative side: a caller that has not named the family
 * cannot know which validator the core will pick.
 */
export function routeRefusesImages(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family?: string | null
): boolean {
  if (!routeIsCore(route)) return false;
  return family === null || family === undefined || family === "";
}

/**
 * What a run that carries a still or a control clip shows on a core route (Z-411): the sentence that says the gateway
 * refuses the job, in the core's own words, or null when the core takes everything the run carries.
 *
 * A first or last frame stays on the core only for the H3 families (`H3_VALIDATOR_FAMILIES`) and the img2img ones
 * (`IMAGE_START_FAMILIES`). A control clip stays nowhere on a core route. Both are sent as they are, not stripped,
 * and the dispatch fails the job with the reason; the note says so.
 */
export function workerRouteNote(
  route: Pick<ModelRoute, "mode" | "forced"> | null | undefined,
  family: string | null | undefined,
  carries: { still: boolean; guide: boolean }
): string | null {
  if (!routeIsCore(route) || family === null || family === undefined || family === "") return null;
  // A start image stays on the core for the H3 families and the img2img ones; the img2img families take no end
  // frame, but the rack's own gates keep one from ever being set on them.
  const stillAccepted = H3_VALIDATOR_FAMILIES.has(family) || IMAGE_START_FAMILIES.has(family);
  const stillRefused = carries.still && !stillAccepted;
  // One clause for a still and a clip together (Z-669, the Z-667 wording nit): the guide sentence adds "base image" to the
  // still's list and always names LoRAs, so their union is the one sentence this run needs, in the core's spelling.
  let reason: string | null = null;
  if (stillRefused && carries.guide) reason = "conditioning inputs (images, guides, mask, base image, LoRAs) are not defined by this route";
  else if (stillRefused) reason = imagesRefusal(family);
  else if (carries.guide) reason = GUIDES_REFUSAL;
  if (reason === null) return null;
  // Forced native: the job is not moved, so the core refuses the same input and the job fails (ipc_engine.cpp:708-709, :830).
  if (route?.forced === true) return `The core refuses ${reason} on this route, so the job will fail.`;
  // The lead says where the run goes; the core's own sentence follows as its reason, verbatim after the colon.
  return workerRunNote(reason);
}

/**
 * The one route line every Studio surface shows when the gateway refuses a run for a reason (the name is from when the
 * run went to the Python worker). The start and end pictures, the reference pictures, the painted area and the continue
 * video all use this same sentence.
 */
export function workerRunNote(reason: string): string {
  return `The gateway refuses this run, so the job is not started: ${reason}. Nothing is stripped.`;
}

/** The one line the Studio shows where the native LTX route drops the negative prompt. */
export const NEGATIVE_NOT_USED_NOTE = "Negative prompt is not used by this model.";

/**
 * True when this checkpoint's native route does not use the negative prompt: the two-stage LTX routes. The H3 pair is
 * not in this answer - it refuses a negative outright, and `coreRefusedSampling` already says so with a worker note.
 * A route that is not a core route makes no claim here.
 */
export function negativeNotUsed(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family: string | null | undefined
): boolean {
  if (!routeIsCore(route) || family === null || family === undefined || family === "") return false;
  return !H3_VALIDATOR_FAMILIES.has(family);
}

// Prompt+ has no route note. On every core route the core's own enhancer rewrites the prompt before any stage tokenises
// it (engine_bridge.py, the dispatch's `job.get("prompt_enhancer") and decision.mode in ("native", "hybrid")`; owner
// report 2026-12-13). The note that once sent it to the Python worker on the H3 pair went with that worker, and so did
// the predicate the deck asked (`promptPlusRunsOnWorker`).

/**
 * The core's sentence for a refused frame, in the spelling that family's validator returns. The two-stage
 * validator names LoRAs in the sentence only for a family whose adapter naming is not ported
 * (`ipc_engine.cpp:476-479`, the same `takes_adapters` gate as `routeRefusesLoras`), so `ltx25_distilled` gets
 * the shorter one and every other family the longer.
 */
export function imagesRefusal(family?: string | null): string {
  const takesAdapters = family !== null && family !== undefined && LORA_TAKING_FAMILIES.has(family);
  return takesAdapters
    ? "conditioning inputs (images, guides, mask) are not defined by this route"
    : "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route";
}

/** The core's sentence for a refused frame, in the spelling every family but `ltx25_distilled` gets. */
export const IMAGES_REFUSAL = imagesRefusal(null);

// ===========================================================================
// Z-382 Export & Post-Processing Contract Helpers (Studio Parity Gap 3 of 5)
// ===========================================================================

/**
 * Sanitizes a custom export filename against illegal filesystem characters.
 * Illegal path characters (\ / : * ? " < > |) and whitespace sequences are replaced with underscores.
 * Returns null if the result is empty or whitespace-only.
 */
export function sanitizeExportFilename(name: string | null | undefined): string | null {
  if (!name || typeof name !== "string") return null;
  const trimmed = name.trim();
  if (trimmed === "") return null;
  const sanitized = trimmed.replace(/[\/:*?"<>|]/g, "_").replace(/\s+/g, "_");
  return sanitized.length > 0 ? sanitized : null;
}

export interface ExportPayloadOptions {
  grainIntensity?: number;
  grainSaturation?: number;
  filename?: string | null;
  riflex?: unknown;
}

export interface ExportPayload {
  filename?: string;
  post_processing?: {
    grain: {
      intensity: number;
      saturation: number;
    };
  };
}

/**
 * Serializes export and post-processing parameters for the generation / export request.
 * Strictly excludes RIFLEx until Z-384 sliding window.
 * When grainIntensity is 0.0, post_processing.grain is omitted to guarantee raw pass-through.
 */
export function serializeExportPayload({
  grainIntensity = 0.0,
  grainSaturation = 0.0,
  filename = null,
  riflex = undefined,
}: ExportPayloadOptions = {}): ExportPayload {
  // RIFLEx guard: strictly reject or drop until Z-384
  if (riflex !== undefined && riflex !== null) {
    throw new Error("RIFLEx is excluded from Z-382 export controls; held for Z-384 sliding window");
  }

  const payload: ExportPayload = {};
  const cleanFilename = sanitizeExportFilename(filename);
  if (cleanFilename) {
    payload.filename = cleanFilename;
  }

  const intensity = Number.isFinite(grainIntensity)
    ? Math.max(0.0, Math.min(1.0, grainIntensity))
    : 0.0;
  const saturation = Number.isFinite(grainSaturation)
    ? Math.max(0.0, Math.min(1.0, grainSaturation))
    : 0.0;

  if (intensity > 0.0) {
    payload.post_processing = {
      grain: {
        intensity,
        saturation,
      },
    };
  }

  return payload;
}

/**
 * Determines whether raw pass-through is used (byte-identical raw render).
 */
export function isRawPassThrough(payload: ExportPayload): boolean {
  return !payload.post_processing || !payload.post_processing.grain;
}

// ===========================================================================
// Z-383 Quality Controls Contract Helpers (Route-Gated Honesty)
// ===========================================================================

export interface QualityState {
  perturbation?: number;
  cfg_star?: boolean;
  apg?: boolean;
  self_refiner?: boolean;
  step_range?: [number, number] | null;
  extra_frames?: number;
  uncertainty_threshold?: number;
}

export const DEFAULT_QUALITY_STATE: Readonly<Required<QualityState>> = Object.freeze({
  perturbation: 0.0,
  cfg_star: false,
  apg: false,
  self_refiner: false,
  step_range: null,
  extra_frames: 0,
  uncertainty_threshold: 0.0,
});

/**
 * Route-gated quality predicate: Native and Hybrid routes refuse advanced quality controls.
 */
export function routeRefusesQuality(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  return routeIsCore(route);
}

/**
 * Validates and serializes the 7 quality knobs.
 * On native/hybrid routes, all 7 knobs are stripped (honesty rule).
 */
export function serializeQualityPayload(
  qualityState: QualityState | null | undefined,
  route: Pick<ModelRoute, "mode"> | null | undefined
): Record<string, unknown> {
  if (routeRefusesQuality(route)) {
    return {};
  }

  const state = { ...DEFAULT_QUALITY_STATE, ...qualityState };
  const payload: Record<string, unknown> = {};

  // 1. perturbation [0.0 - 1.0]
  if (typeof state.perturbation === "number" && state.perturbation > 0.0) {
    payload.perturbation = Math.max(0.0, Math.min(1.0, state.perturbation));
  }

  // 2. cfg_star (boolean)
  if (state.cfg_star === true) {
    payload.cfg_star = true;
  }

  // 3. apg (boolean)
  if (state.apg === true) {
    payload.apg = true;
  }

  // 4. self_refiner (boolean)
  if (state.self_refiner === true) {
    payload.self_refiner = true;
  }

  // 5. step_range [start, end]
  if (Array.isArray(state.step_range) && state.step_range.length === 2) {
    const [start, end] = state.step_range;
    if (start > end) {
      throw new Error(`step_range start (${start}) cannot exceed end (${end})`);
    }
    payload.step_range = [Math.max(0, Math.trunc(start)), Math.max(0, Math.trunc(end))];
  }

  // 6. extra_frames [0 - 16]
  if (typeof state.extra_frames === "number" && state.extra_frames > 0) {
    payload.extra_frames = Math.max(0, Math.min(16, Math.trunc(state.extra_frames)));
  }

  // 7. uncertainty_threshold [0.0 - 1.0]
  if (typeof state.uncertainty_threshold === "number" && state.uncertainty_threshold > 0.0) {
    payload.uncertainty_threshold = Math.max(0.0, Math.min(1.0, state.uncertainty_threshold));
  }

  return payload;
}

/**
 * True when a first or last frame ENDS the job: the core refuses it on this route and nothing moves the job off the core.
 *
 * `routeRefusesImages` is what the core's validator does with a frame. It is the whole answer only when nothing sits
 * between the request and the core. Since Z-411 something does: the gateway's route decision reads what the request
 * carries (`backend/app/engine/ipc/routing.py`, `job_inputs` and `_refused_input`) and makes a job not runnable when
 * its first or last frame is one the native route does not define, so a frame is a job the dispatch fails with the
 * reason, not a job that dies at the core after the queue wait. The one route that skips that decision is a forced one
 * (`ZETHUS_FORCE_ROUTE=native`, `route.forced`): there the core gets the job as it is and refuses it, so the rack keeps
 * the slots off (Z-275's reason, which now holds for that route alone). Before this predicate the rack switched the
 * slots off on every core route and the run left the picture out, so an image-to-video request on LTX ran as
 * text-to-video without a word (the NVIDIA cell's first Studio session, 2026-11-04 07:46).
 */
export function routeFailsOnImages(
  route: Pick<ModelRoute, "mode" | "forced"> | null | undefined,
  family?: string | null
): boolean {
  return routeRefusesImages(route, family) && route?.forced === true;
}

/**
 * True when a first or last frame makes the gateway refuse the job (Z-411; the name is from when it moved the job to
 * the Python worker): the core would refuse it on this route and the gateway, not being forced, makes the job not
 * runnable with the reason. The rack offers the slots and says so; the run sends the picture.
 *
 * The core can take either picture itself, each through a stage of its own that the gateway publishes on the route:
 * `first_frame` (the picture replaces the clip's first frame) and `last_frame` (the picture is appended to the clip as a
 * guide). A picture the core takes does not get the job refused; the other one still does. A caller that does not say
 * which frame it asks about gets the answer for either of them: the job is refused when ANY picture it could carry
 * would get it refused.
 */
export function routeMovesImagesToWorker(
  route: Pick<ModelRoute, "mode" | "forced" | "first_frame" | "last_frame"> | null | undefined,
  family?: string | null,
  frame?: "start" | "end"
): boolean {
  if (!(routeRefusesImages(route, family) && route?.forced !== true)) return false;
  if (frame === "start") return route?.first_frame !== true;
  if (frame === "end") return route?.last_frame !== true;
  return route?.first_frame !== true || route?.last_frame !== true;
}

/**
 * True when this route's core holds the clip's first frame itself (`first_frame` on the route, the gateway's
 * `routing.first_frame_stage`): a first frame is a job that stays on the core, the picture sent to it as pixels and
 * turned into latents by the core's own video encoder (`routing.picture_encode_stage`). It is a statement about the
 * core route, so a forced native route (which skips the gateway's decision, and whose core is handed the job as it
 * is) and a route that is not a core route make none.
 */
export function routeHoldsFirstFrame(
  route: Pick<ModelRoute, "mode" | "forced" | "first_frame"> | null | undefined,
  family?: string | null
): boolean {
  return route?.first_frame === true && routeRefusesImages(route, family) && route?.forced !== true;
}

/**
 * True when this route's core guides the clip with the last frame itself (`last_frame` on the route, the gateway's
 * `routing.last_frame_stage`), on the same terms as `routeHoldsFirstFrame` and independent of it: the two stages are
 * judged and claimed apart, so a core can hold either, both or neither.
 */
export function routeHoldsLastFrame(
  route: Pick<ModelRoute, "mode" | "forced" | "last_frame"> | null | undefined,
  family?: string | null
): boolean {
  return route?.last_frame === true && routeRefusesImages(route, family) && route?.forced !== true;
}

// The frame notes (the `*_TO_WORKER_NOTE` names are from when such a picture moved the job to the Python worker). A picture the
// route does not take gets the job refused by the gateway; one the core takes is encoded by the core's own video encoder
// (the gateway sends it as prepared pixels, `routing.picture_encode_stage`). No panel reads these today: the rack shows
// `workerRouteNote`. The old notes also promised a few seconds and latents "kept for the same picture at the same size";
// those were the Python encoder's timing and cache, not shown for the core's picture stage, and are not claimed here.
/** What the rack says under its slots when a frame gets the job refused and the core takes neither frame. */
export const IMAGES_TO_WORKER_NOTE =
  "A first or last frame makes the gateway refuse this job: this checkpoint's route takes neither picture, so the job is not started.";

/** What the rack says when only a last frame gets the job refused, because the core holds a first one. */
export const LAST_FRAME_TO_WORKER_NOTE =
  "A last frame makes the gateway refuse this job: the C++ engine holds a first frame but takes no last one, so the job is not started.";

/** What the rack says when only a first frame gets the job refused, because the core guides the clip with a last one. */
export const FIRST_FRAME_TO_WORKER_NOTE =
  "A first frame makes the gateway refuse this job: the C++ engine takes a last frame but no first one, so the job is not started.";

/** What the rack says under a first frame the core holds, when the core takes a last frame too. */
export const FIRST_FRAME_ON_CORE_BASE =
  "The C++ engine holds this clip's first frame at your picture: the core's video encoder turns it into latents once, " +
  "before the denoise, and the clip is rendered on the core.";

/** What the rack says under a first frame the core holds, when a last frame would still get the job refused. */
export const FIRST_FRAME_ON_CORE_NOTE = `${FIRST_FRAME_ON_CORE_BASE} A last frame would make the gateway refuse the job.`;

/** What the rack says under a last frame the core takes, when the core takes a first frame too. */
export const LAST_FRAME_ON_CORE_BASE =
  "The C++ engine guides this clip with your last frame (one more frame of work in both passes): the core's video " +
  "encoder turns it into latents once, before the denoise, and the clip is rendered on the core.";

/** What the rack says under a last frame the core takes, when a first frame would still get the job refused. */
export const LAST_FRAME_ON_CORE_NOTE = `${LAST_FRAME_ON_CORE_BASE} A first frame would make the gateway refuse the job.`;

/** What the rack says when the core takes both pictures of the clip. */
export const BOTH_FRAMES_ON_CORE_NOTE =
  "The C++ engine holds this clip's first frame at your first picture and guides it with your last one: the core's " +
  "video encoder turns each into latents once, before the denoise, and the clip is rendered on the core.";

/** Which pictures sit in the rack's two frame slots (the first frame's can be the composer's own still). */
export interface RackPictures {
  start: boolean;
  end: boolean;
}

/** What the rack says under its slots about where the clip with these pictures runs: where, and the sentence. */
export interface RackFrameNote {
  /** `worker` is the old word for "the gateway refuses this job" (it used to move the job to the Python worker); `core` for a picture the core takes. */
  where: "worker" | "core";
  text: string;
}

/**
 * The one note about the pictures in the frame slots, or null when there is nothing to say.
 *
 * A picture the route does not take gets the job refused, and the note says which: neither frame taken (every
 * route but the NVIDIA cell's), only the first (a last frame is refused), only the last (a first frame is refused). A job
 * whose pictures the core takes all stays on the core, and the note says what the core does with them (and, with one
 * stage taken, which picture would still get the job refused). Only the pictures in the slots count: an empty slot says nothing.
 */
export function rackFrameNote(
  route: Pick<ModelRoute, "mode" | "forced" | "first_frame" | "last_frame"> | null | undefined,
  family: string | null | undefined,
  pictures: RackPictures
): RackFrameNote | null {
  const startHeld = routeHoldsFirstFrame(route, family);
  const endHeld = routeHoldsLastFrame(route, family);
  const moves =
    (pictures.start && routeMovesImagesToWorker(route, family, "start")) ||
    (pictures.end && routeMovesImagesToWorker(route, family, "end"));
  if (moves) {
    return { where: "worker", text: startHeld ? LAST_FRAME_TO_WORKER_NOTE : endHeld ? FIRST_FRAME_TO_WORKER_NOTE : IMAGES_TO_WORKER_NOTE };
  }
  const startOnCore = pictures.start && startHeld;
  const endOnCore = pictures.end && endHeld;
  if (startOnCore && endOnCore) return { where: "core", text: BOTH_FRAMES_ON_CORE_NOTE };
  if (startOnCore) return { where: "core", text: endHeld ? FIRST_FRAME_ON_CORE_BASE : FIRST_FRAME_ON_CORE_NOTE };
  if (endOnCore) return { where: "core", text: startHeld ? LAST_FRAME_ON_CORE_BASE : LAST_FRAME_ON_CORE_NOTE };
  return null;
}
