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
// Generate button. Every sentence names only the lengths this family's own Length row offers (QA's drive, 14:28): on FastH3
// none of them takes the rule, and the sentences say so rather than point at lengths the page does not offer.
import { MAX_GUIDE_FRAMES } from "@/lib/conditioning";
import { H3_FRAME_OFFSET, H3_FRAME_STEP } from "@/lib/clipLength";

/** The families whose gateway counts a control video's pictures (backend/app/main.py `H3_VIDEO_COUNT_FAMILIES`). */
export const H3_CONTROL_VIDEO_FAMILIES: ReadonlySet<string> = new Set(["h3_fl2va", "h3_eros", "h3_fasth3_omni", "h3_fasth3_omni_w4a8"]);

/**
 * The guide mode the wire sends for a clip that travels (gateway.ts: "VG" only when the store says VG, otherwise "V").
 * Under the Z-824 rule the empty mode ("No control") is not on the wire at all - a clip travels only beside a chosen
 * mode - so this function is consulted for travelling clips only.
 */
export function wireGuideMode(mode: string | null | undefined): "V" | "VG" {
  return mode === "VG" ? "VG" : "V";
}

/**
 * True when a held clip goes to the engine as a control video the gateway counts: an H3 control family, a clip held,
 * and the mode explicitly V. The empty mode is excluded since Z-824 (the owner's word on the row): "No control"
 * means the clip does not leave the browser, so there is nothing on the wire for the count rule to bind. The masked
 * families default to VG (Z-676), which the gateway does not count, so they are not constrained here either.
 */
export function h3ControlVideoActive(family: string | null | undefined, mode: string | null | undefined, held: boolean): boolean {
  return held && typeof family === "string" && H3_CONTROL_VIDEO_FAMILIES.has(family) && mode === "V";
}

/** True when `count` pictures is a control video the gateway takes: 5 + 17n, at least 5, at most the picture cap. */
export function isH3ControlPictureCount(count: number): boolean {
  return Number.isInteger(count) && count >= H3_FRAME_OFFSET && count <= MAX_GUIDE_FRAMES
    && (count - H3_FRAME_OFFSET) % H3_FRAME_STEP === 0;
}

/** Every count the rule takes inside the cap: 5, 22, 39 and 56 on the 64-picture cap. */
export const H3_CONTROL_PICTURE_COUNTS: readonly number[] = Array.from({ length: MAX_GUIDE_FRAMES }, (_, i) => i + 1)
  .filter((count) => isH3ControlPictureCount(count));

/** One Length chip of a family: the frames the engine renders for it and the duration that names it (`clipOptions` rows). */
export interface H3LengthRow {
  frames: number;
  preset: number;
}

/** The Length chips of a family that the rule takes, shortest first: the only lengths a control video can run at there. */
export function h3ControlRuleRows(offered: readonly H3LengthRow[]): H3LengthRow[] {
  return offered.filter((row) => isH3ControlPictureCount(row.frames)).sort((a, b) => a.frames - b.frames);
}

/** The counts the rule takes, with the cap: "5, 22, 39, 56 within 64". */
function countsWords(): string {
  return `${H3_CONTROL_PICTURE_COUNTS.join(", ")} within ${MAX_GUIDE_FRAMES}`;
}

/** The durations of some rule rows, as the chips name them: "1 s or 2 s". */
function durations(rows: readonly H3LengthRow[]): string {
  return rows.map((row) => `${row.preset} s`).join(" or ");
}

/** Why a count is off the rule: over the cap, or on the lattice but over it, or off the lattice. */
function countWhy(count: number): string {
  return count > MAX_GUIDE_FRAMES ? `is over the ${MAX_GUIDE_FRAMES}-picture cap` : "is not on the 5 + 17n rule";
}

/**
 * The sentence for a control clip that is already held and whose count the rule does not take, or null when the gateway takes
 * the count. It names the count and the rule, says the held clip is not re-sampled when the length moves, and names only the
 * lengths the family's Length row offers that take the rule (`offered`, the chips' rows). `offered` null means the chips are
 * not known yet, and the sentence then names no length at all.
 */
export function h3ControlCountProblem(count: number, offered: readonly H3LengthRow[] | null = null): string | null {
  if (isH3ControlPictureCount(count)) return null;
  const rows = offered === null ? null : h3ControlRuleRows(offered);
  const next = rows === null
    ? "Remove it and drop it again at a length the rule takes."
    : rows.length > 0
      ? `Remove it and drop it again at ${durations(rows)}.`
      : "No length on this family takes a control video's count, so remove the clip.";
  return `A held control video is ${count} pictures, which ${countWhy(count)}; the rule takes ${countsWords()}. `
    + `The clip is not re-sampled when the length moves. ${next}`;
}

/** The sentence for a clip that would be sampled as a control video off the rule: not sampled, and the lengths that take it. */
function refusalSentence(count: number, offered: readonly H3LengthRow[] | null): string {
  const rows = offered === null ? null : h3ControlRuleRows(offered);
  const next = rows === null
    ? "Pick a length the rule takes and drop the clip again."
    : rows.length > 0
      ? `Pick a length the rule takes on this family (${durations(rows)}) and drop the clip again.`
      : "No length on this family takes a control video's count, so this clip is not sampled.";
  return `A control video on this family takes 5 + 17n pictures (${countsWords()}); this clip would be ${count} pictures, which `
    + `${countWhy(count)}. ${next}`;
}

/** The length chip decision: while a control video is held, a chip whose count the rule does not take is disabled. */
export function h3ControlChipCapped(controlVideoOn: boolean, frames: number): boolean {
  return controlVideoOn && !isH3ControlPictureCount(frames);
}

/** The note under the Length row while a control video is held: which lengths take it on this family, or that none does. */
export function h3ControlLengthNote(offered: readonly H3LengthRow[] | null): string {
  const lead = `A held control video takes ${H3_CONTROL_PICTURE_COUNTS.join(", ")} pictures on this family`;
  if (offered === null) return `${lead}, so only those lengths are offered while it is held.`;
  const rows = h3ControlRuleRows(offered);
  return rows.length > 0
    ? `${lead}, so only the lengths that take it (${durations(rows)}) are offered while it is held.`
    : `${lead}, and no length on this family takes one, so a control video cannot be held here.`;
}

/**
 * The sampling decision: the sentence to show instead of sampling a clip of `seconds` at `fps`, or null to sample it. Only a
 * clip that will be sent as a control video the gateway counts is refused; the count is the one the rack would sample, and
 * `offered` is the family's Length rows (null while they are not known).
 */
export function h3ControlSampleRefusal(
  family: string | null | undefined,
  mode: string | null | undefined,
  seconds: number,
  fps: number | null | undefined,
  offered: readonly H3LengthRow[] | null = null,
): string | null {
  if (!h3ControlVideoActive(family, mode, true)) return null;
  const count = Math.round(seconds * (fps ?? 24));
  return isH3ControlPictureCount(count) ? null : refusalSentence(count, offered);
}
