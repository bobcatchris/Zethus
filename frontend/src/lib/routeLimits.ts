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
// refuses it. The hybrid mode is not a separate answer: `ltx25_distilled` runs `mode: "hybrid"` with the text
// encoder in the worker (`native_routes.json`), the transformer and its adapters on the core, and the gateway
// forwards the stack into the spec (`ipc/native_client.py:356-367`).
//
// The legacy worker is the Python path, where `_profile_pipe` attaches adapters at load (engine_bridge.py:953)
// and `camera_motion_prompt` turns the move into prompt tokens - so `legacy` takes both.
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
export const LORA_TAKING_FAMILIES: ReadonlySet<string> = new Set(["ltx25_distilled", "ltx2_5_distilled"]);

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
 * True when a camera move other than "static" would fail the job.
 *
 * Both validators refuse a move (`ipc_engine.cpp`), so a core route fails it unless the gateway has turned the move into words in the prompt
 * first and kept it from the core - which is what a route's `camera_motion` says (M1-048: `routing.RouteDecision.camera_motion`,
 * `engine_bridge.fold_camera_move`). A forced native route skips that step and publishes no such flag, so it still refuses.
 */
export function routeRefusesCameraMove(
  route: Pick<ModelRoute, "mode" | "forced" | "camera_motion"> | null | undefined
): boolean {
  return routeIsCore(route) && (route?.camera_motion !== true || route?.forced === true);
}

/** The core's sentence for a move it will not take, with the move's id in it (as the core writes it). */
export function cameraMoveRefusal(move: string): string {
  return `the camera move '${move}' is not defined by this route (only 'static': the staged text carries no move)`;
}

/** The core's sentence for a LoRA list. */
export const LORA_REFUSAL =
  "conditioning inputs (images, guides, mask, LoRAs) are not defined by this route";

/**
 * The sampling values a core route accepts. It has no classifier-free guidance (one model call per step, the
 * guide fixed at 1.0) and it generates from the staged noise, so anything but these three is refused - in the
 * core's words: "cfg must be 1.0 for this route ... 0 takes the route's guide" (`ipc_engine.cpp:555`) and
 * "denoising_strength is not defined by this route" (`:558`).
 *
 * The negative prompt is the one that bites hardest: an empty string stages nothing, and a non-empty one is
 * encoded into `negative_text_hidden_states` (`engine_bridge.py:2384`) which `validate_h3_job` refuses at `:535`.
 * Every shipped style appends an avoidance clause (`composeStyledNegative`), so on an H3 checkpoint *picking any
 * style at all* used to make the job fail - not an edge case, the default path.
 */
export interface CoreSampling {
  cfg: number;
  denoisingStrength: number;
  /** False when the route has no negative conditioning, i.e. the negative must be sent empty. */
  negative: boolean;
}

export function coreFixedSampling(route: Pick<ModelRoute, "mode"> | null | undefined): CoreSampling | null {
  if (!routeIsCore(route)) return null;
  return { cfg: 1, denoisingStrength: 1, negative: false };
}

/**
 * True when this checkpoint's run reads a guidance scale (owner msg-59/60: a control the model cannot use is not drawn).
 *
 * A core route has none (`coreFixedSampling`: one model call per step, the guide pinned at 1.0). On the worker the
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
 */
export function stepsFixedReason(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family: string | null | undefined,
  solver: string | null | undefined
): StepsFixedReason | null {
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
 * different question from which *route* carries one - `h3_fl2va` and `ltx25_distilled` are on the list and both
 * run on the core, so a control clip on either was a job that died at the core after the queue wait (Z-273).
 */
export function routeRefusesGuides(route: Pick<ModelRoute, "mode"> | null | undefined): boolean {
  return routeIsCore(route);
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
 * (every other route: the gateway sends it to the Python worker, Z-411).
 *
 * This is the one refusal that depends on *which* core validator runs, not on the route alone. The two-stage
 * validator refuses both frames with the guides: `spec.image_start || spec.image_end || spec.mask ||
 * spec.base_image || !spec.guide_frames.empty()` (`native/core/src/ipc_engine.cpp:447`). The H3 validator does
 * not - it takes both, provided the job carries the staged latent it conditions from
 * (`:528` first_frame_latent, `:531` end_frame_latent). Which one runs is decided by the family
 * (`:637-640`), so `ltx25_distilled` / `ltx25_uncensored` on the core refuse a frame and `h3_fl2va` takes one.
 *
 * The rack's `END_FAMILIES` is about which pipeline reads a frame, which is a different question from which
 * route carries one: `ltx25_distilled` is on both lists and runs on the core, so a first or last frame there
 * was a job that died at the core after the queue wait (Z-275) until the gateway learned to move it (Z-411).
 *
 * Omit `family` and the answer is "refused", the conservative side: a caller that has not named the family
 * cannot know which validator the core will pick.
 */
export function routeRefusesImages(
  route: Pick<ModelRoute, "mode"> | null | undefined,
  family?: string | null
): boolean {
  if (!routeIsCore(route)) return false;
  if (family === null || family === undefined || family === "") return true;
  return !H3_VALIDATOR_FAMILIES.has(family);
}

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

/**
 * True when a first or last frame ENDS the job: the core refuses it on this route and nothing moves the job off the core.
 *
 * `routeRefusesImages` is what the core's validator does with a frame. It is the whole answer only when nothing sits
 * between the request and the core. Since Z-411 something does: the gateway's route decision reads what the request
 * carries (`backend/app/engine/ipc/routing.py`, `job_inputs` and `_refused_input`) and answers "the Python worker runs
 * it" for a job whose first or last frame the native route does not define, so a frame is a job that runs on the worker,
 * not a job that dies at the core after the queue wait. The one route that skips that decision is a forced one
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
 * True when a first or last frame moves the job from the native core to the Python worker (Z-411): the core would
 * refuse it on this route and the gateway, not being forced, sends the job to the worker with the reason. The rack
 * offers the slots and says so; the run sends the picture.
 *
 * The core can take either picture itself, each through a stage of its own that the gateway publishes on the route:
 * `first_frame` (the picture replaces the clip's first frame) and `last_frame` (the picture is appended to the clip as a
 * guide). A picture the core takes does not move the job; the other one still does. A caller that does not say which
 * frame it asks about gets the answer for either of them: the job moves when ANY picture it could carry would move it.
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
 * `routing.first_frame_stage`): a first frame is a job that stays on the core, with the picture turned into latents by
 * the worker's video encoder first. It is a statement about the core route, so a forced native route (which skips the
 * gateway's decision, and whose core is handed the job as it is) and a legacy route make none.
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

/** What the rack says under its slots when a frame moves the job to the worker and the core takes neither frame. */
export const IMAGES_TO_WORKER_NOTE =
  "A first or last frame sends this job to the Python worker: this checkpoint's native route takes none, so the job runs " +
  "there, which is slower than a native clip and does not use the C++ engine.";

/** What the rack says when only a last frame moves the job, because the core holds a first one. */
export const LAST_FRAME_TO_WORKER_NOTE =
  "A last frame sends this job to the Python worker: the C++ engine holds a first frame but takes no last one, so the job " +
  "runs there, which is slower than a native clip and does not use the C++ engine.";

/** What the rack says when only a first frame moves the job, because the core guides the clip with a last one. */
export const FIRST_FRAME_TO_WORKER_NOTE =
  "A first frame sends this job to the Python worker: the C++ engine takes a last frame but no first one, so the job " +
  "runs there, which is slower than a native clip and does not use the C++ engine.";

/** What the rack says under a first frame the core holds, when the core takes a last frame too. */
export const FIRST_FRAME_ON_CORE_BASE =
  "The C++ engine holds this clip's first frame at your picture: the worker's video encoder turns it into latents once " +
  "(a few seconds, kept for the same picture at the same size) and the clip is rendered on the core.";

/** What the rack says under a first frame the core holds, when a last frame would still move the job. */
export const FIRST_FRAME_ON_CORE_NOTE = `${FIRST_FRAME_ON_CORE_BASE} A last frame would send the job to the Python worker.`;

/** What the rack says under a last frame the core takes, when the core takes a first frame too. */
export const LAST_FRAME_ON_CORE_BASE =
  "The C++ engine guides this clip with your last frame (one more frame of work in both passes): the worker's video " +
  "encoder turns it into latents once (a few seconds, kept for the same picture at the same size) and the clip is " +
  "rendered on the core.";

/** What the rack says under a last frame the core takes, when a first frame would still move the job. */
export const LAST_FRAME_ON_CORE_NOTE = `${LAST_FRAME_ON_CORE_BASE} A first frame would send the job to the Python worker.`;

/** What the rack says when the core takes both pictures of the clip. */
export const BOTH_FRAMES_ON_CORE_NOTE =
  "The C++ engine holds this clip's first frame at your first picture and guides it with your last one: the worker's " +
  "video encoder turns each into latents once (a few seconds each, kept for the same picture at the same size) and the " +
  "clip is rendered on the core.";

/** Which pictures sit in the rack's two frame slots (the first frame's can be the composer's own still). */
export interface RackPictures {
  start: boolean;
  end: boolean;
}

/** What the rack says under its slots about where the clip with these pictures runs: where, and the sentence. */
export interface RackFrameNote {
  where: "worker" | "core";
  text: string;
}

/**
 * The one note the rack shows about the pictures in its frame slots, or null when there is nothing to say.
 *
 * A picture the route does not take moves the job to the worker, and the note says which: neither frame taken (every
 * route but the NVIDIA cell's), only the first (a last frame moves it), only the last (a first frame moves it). A job
 * whose pictures the core takes all stays on the core, and the note says what the core does with them (and, with one
 * stage taken, which picture would still move the job). Only the pictures in the slots count: an empty slot says nothing.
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
