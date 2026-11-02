/**
 * The "develop" look of a render in progress: the live preview starts out soft and washed,
 * and sharpens and warms up as the steps complete, instead of showing raw early-step noise.
 * Pure helpers, shared by the stage and its probe.
 */

/** Blur at step zero, as a share of the preview box's shorter side (11 px on a 324 px box). */
export const DEVELOP_BLUR_SHARE = 0.035;

/** Colour held back at step zero (1 = fully saturated). */
const DEVELOP_SATURATION_FLOOR = 0.6;

function clamp01(value: number): number {
  return Number.isFinite(value) ? Math.min(1, Math.max(0, value)) : 0;
}

/**
 * Blur radius in px at `progress` (0..1). The exponent keeps the picture soft through the early
 * steps, where a preview is mostly noise, and clears it over the last ones, where the detail lands.
 */
export function developBlur(progress: number, shortSide: number): number {
  if (!(shortSide > 0)) return 0;
  return shortSide * DEVELOP_BLUR_SHARE * Math.pow(1 - clamp01(progress), 1.6);
}

/** Saturation multiplier at `progress`: the colour comes in as the picture sharpens. */
export function developSaturation(progress: number): number {
  return DEVELOP_SATURATION_FLOOR + (1 - DEVELOP_SATURATION_FLOOR) * clamp01(progress);
}

/** Zoom that pushes the blur's transparent fringe outside the box (1 when nothing is blurred). */
export function developScale(blurPx: number, shortSide: number): number {
  if (!(shortSide > 0) || !(blurPx > 0)) return 1;
  return 1 + (blurPx * 2.4) / shortSide;
}

/**
 * What the sharpening reads from one telemetry sample. A job reports in units of its own phase:
 * Prompt+ tokens while it writes, text-encoder layers while loading, denoising steps, then VAE tiles
 * while decoding, and a model with
 * a second pass counts its steps again from 1. Only the denoising steps say how developed the picture is.
 */
export interface DevelopSample {
  status: string;
  step: number;
  totalSteps: number;
}

export interface DevelopState {
  /** The job the progress belongs to; null while nothing renders. */
  jobKey: string | null;
  progress: number;
}

export const DEVELOP_IDLE: DevelopState = { jobKey: null, progress: 0 };

/**
 * The next develop state. Progress follows the denoising steps, ignores every other phase, never moves
 * backwards inside a job (a second pass or a decode restarts its counter), and restarts for a new job.
 * Returns `state` itself when nothing changed, so it can drive a render-time state update.
 */
export function advanceDevelop(
  state: DevelopState,
  jobKey: string | null,
  sample: DevelopSample | null
): DevelopState {
  if (jobKey === null) return state.jobKey === null && state.progress === 0 ? state : DEVELOP_IDLE;
  const current = state.jobKey === jobKey ? state : { jobKey, progress: 0 };
  const reading =
    sample !== null && sample.status === "denoising" && sample.totalSteps > 0
      ? clamp01(sample.step / sample.totalSteps)
      : 0;
  return reading > current.progress ? { jobKey, progress: reading } : current;
}

/**
 * True when `next` is as far along as `previous` (as a share of its own total), so a restarted
 * counter (a second pass) never rewinds an item's progress. Unknown previous progress always yields.
 */
export function isFurtherAlong(
  previous: { step?: number; totalSteps?: number },
  next: { step: number; totalSteps: number }
): boolean {
  const previousTotal = previous.totalSteps ?? 0;
  if (!(previousTotal > 0) || !(next.totalSteps > 0)) return true;
  return next.step * previousTotal >= (previous.step ?? 0) * next.totalSteps;
}

/**
 * The step counter's wording for the phase it counts: "Loading 7/24", "Step 3/8", "Decoding 2/9".
 * Prompt+ counts tokens against the most it may write, which is rarely reached, so it reads as a plain
 * "Writing prompt" rather than a fraction that stops short. The core's own phases (Item F) carry no
 * step count of their own, so they name the work instead of printing "0/11" over it.
 *
 * The step is clamped to its total (Z-341): the wire's `step` and `total_steps` are both per-phase counters that
 * restart at every phase boundary, so a packet can carry a step past the total the Studio kept, and this label
 * printed "Step 11/8" on a 481-frame job. A counter above its total is not a reading.
 */
export function counterLabel(status: string, step: number, totalSteps: number): string {
  if (status === "enhancing") return "Writing prompt";
  if (status === "encoding") return "Encoding the prompt";
  if (status === "audio_decode") return "Decoding audio";
  if (status === "exporting") return "Writing the file";
  if (status === "finalising") return "Finishing";
  const unit = status === "loading" ? "Loading" : status === "decoding_vae" ? "Decoding" : "Step";
  if (!(totalSteps > 0)) return unit;
  const counted = Math.min(Math.max(0, Math.floor(step)), Math.floor(totalSteps));
  return `${unit} ${counted}/${totalSteps}`;
}
