// Z-682 (Argon msg-611): the H3 control video's picture count, named and constrained in the Studio before submit.
//
// On the three H3 families the gateway takes a control video (guide mode V) only as 5 + 17n pictures, at most 64
// (`H3_VIDEO_COUNT_FAMILIES`, `h3_video_count_ok` and `MAX_GUIDE_FRAMES` in backend/app/main.py), and refuses any other
// count with a 422 that names the rule (Z-679). The Studio sends that count, so the Studio can know it before a job exists:
// the clip is sampled into stills at the length asked for, and a length over 64 frames was clamped to 64, which is off the
// rule. This module is the Studio's own copy of the rule. The gateway's 422 stays the backstop.
//
// Nothing here changes the user's pictures. The rule names a count; while a control video is held, the length chips offer
// only the lengths whose count meets it; and a clip that would be sent off the rule is not sampled, or is named under the
// Generate button.
import { MAX_GUIDE_FRAMES } from "@/lib/conditioning";
import { H3_FRAME_OFFSET, H3_FRAME_STEP } from "@/lib/clipLength";

/** The families whose gateway counts a control video's pictures (backend/app/main.py `H3_VIDEO_COUNT_FAMILIES`). */
export const H3_CONTROL_VIDEO_FAMILIES: ReadonlySet<string> = new Set(["h3_fl2va", "h3_eros", "h3_fasth3_omni"]);

/**
 * The guide mode the wire sends for a held control clip (gateway.ts: "VG" only when the store says VG, otherwise "V" on
 * these non-raw families, the empty mode included). The count rule follows the wire, not the store's raw letter.
 */
export function wireGuideMode(mode: string | null | undefined): "V" | "VG" {
  return mode === "VG" ? "VG" : "V";
}

/**
 * True when a held clip goes to the engine as a control video the gateway counts: an H3 control family, a clip held, and a
 * mode the wire sends as V (any mode but VG; the empty mode is V on the wire). The masked families default to VG (Z-676),
 * which the gateway does not count, so they are not constrained here.
 */
export function h3ControlVideoActive(family: string | null | undefined, mode: string | null | undefined, held: boolean): boolean {
  return held && typeof family === "string" && H3_CONTROL_VIDEO_FAMILIES.has(family) && wireGuideMode(mode) === "V";
}

/** True when `count` pictures is a control video the gateway takes: 5 + 17n, at least 5, at most the picture cap. */
export function isH3ControlPictureCount(count: number): boolean {
  return Number.isInteger(count) && count >= H3_FRAME_OFFSET && count <= MAX_GUIDE_FRAMES
    && (count - H3_FRAME_OFFSET) % H3_FRAME_STEP === 0;
}

/** Every count the rule takes inside the cap: 5, 22, 39 and 56 on the 64-picture cap. */
export const H3_CONTROL_PICTURE_COUNTS: readonly number[] = Array.from({ length: MAX_GUIDE_FRAMES }, (_, i) => i + 1)
  .filter((count) => isH3ControlPictureCount(count));

/**
 * The sentence the Studio shows when a control video of `count` pictures would be refused, or null when the gateway takes
 * that count. It names the count and the rule, and never changes the pictures.
 */
export function h3ControlCountProblem(count: number): string | null {
  if (isH3ControlPictureCount(count)) return null;
  const why = count > MAX_GUIDE_FRAMES ? `is over the ${MAX_GUIDE_FRAMES}-picture cap` : "is not on the 5 + 17n rule";
  return `A control video on this family takes 5 + 17n pictures (${H3_CONTROL_PICTURE_COUNTS.join(", ")} within ${MAX_GUIDE_FRAMES}); `
    + `${count} pictures ${why}. Pick a length the rule takes (1 or 2 s), or remove the control clip.`;
}

/** The length chip decision: while a control video is held, a chip whose count the rule does not take is disabled. */
export function h3ControlChipCapped(controlVideoOn: boolean, frames: number): boolean {
  return controlVideoOn && !isH3ControlPictureCount(frames);
}

/**
 * The sampling decision: the sentence to show instead of sampling a clip of `seconds` at `fps`, or null to sample it. Only a
 * clip that will be sent as a control video the gateway counts is refused; the count is the one the rack would sample.
 */
export function h3ControlSampleRefusal(
  family: string | null | undefined,
  mode: string | null | undefined,
  seconds: number,
  fps: number | null | undefined,
): string | null {
  if (!h3ControlVideoActive(family, mode, true)) return null;
  return h3ControlCountProblem(Math.round(seconds * (fps ?? 24)));
}
