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
