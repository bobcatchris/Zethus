// Clip length: the frame counts a video checkpoint can render, and the presets
// the inspector's Length chips offer.
//
// Every video family renders on its own frame grid (Wan 2.2 takes 4k + 1
// frames at 16 fps, LTX 8k + 1 at 24 fps, MiniMax H3 17k + 5 at 24 fps) and is
// asked for a clip by frames, not seconds. The gateway lists the grid with each
// video checkpoint (GET /api/v1/models -> `clip`). This file turns a length
// into the count the engine will actually render, with the same round-up as
// engine_bridge.snap_frames (tools/ops/probe_clip_length.py compares the two),
// so the chip always names what will run and a request never needs rounding.
//
// The chips are seconds, because that is what a director asks for; the frame
// count follows from the family's own rate and grid. A second of Wan 2.2 is 17
// frames, of LTX-Video 25, of MiniMax H3 22 - the same "2 s" label is a
// different number of frames on each, and the chip says which.
import type { ClipSpec } from "@/types/zethus";

/** Durations (in seconds) the chips offer; each becomes the nearest count on the checkpoint's grid. */
export const CLIP_PRESET_SECONDS = [1, 2, 3, 4, 5] as const;

/** Longest length a chip asks for, in seconds. */
export const CLIP_MAX_SECONDS = CLIP_PRESET_SECONDS[CLIP_PRESET_SECONDS.length - 1];

/** Duration a fresh workspace asks for: 2 s, the shortest clip that reads as motion on every family. */
export const DEFAULT_CLIP_SECONDS = 2;

/** A fallback frame count for a snapshot with no length on it. */
export const DEFAULT_CLIP_FRAMES = 33;

/** Smallest valid frame count that is at least `requested` (never below the checkpoint's minimum). */
export function snapFrames(clip: ClipSpec, requested: number): number {
  const wanted = Number.isFinite(requested) ? Math.round(requested) : DEFAULT_CLIP_FRAMES;
  const steps = Math.max(1, Math.ceil((wanted - clip.frame_offset) / clip.frame_step));
  return Math.max(clip.min_frames, clip.frame_offset + clip.frame_step * steps);
}

/**
 * Frames a family renders for `seconds`: the count on its grid nearest to the duration asked for,
 * never below its minimum. Nearest, not rounded up, so "5 s" on a 24 fps 17n+5 family is 124 frames
 * (5.2 s) rather than the 141 frames (5.9 s) that rounding up would give.
 */
export function framesForSeconds(clip: ClipSpec, seconds: number): number {
  const wanted = Number.isFinite(seconds) && seconds > 0 ? seconds : DEFAULT_CLIP_SECONDS;
  const steps = Math.max(0, Math.round((wanted * clip.fps - clip.frame_offset) / clip.frame_step));
  return Math.max(clip.min_frames, clip.frame_offset + clip.frame_step * steps);
}

/** Playing time of `frames` frames. */
export function clipSeconds(clip: ClipSpec, frames: number): number {
  return clip.fps > 0 ? frames / clip.fps : 0;
}

/** "0.3 s", "2.1 s", "12 s": one decimal below ten seconds. */
export function formatSeconds(seconds: number): string {
  return `${seconds < 10 ? seconds.toFixed(1) : seconds.toFixed(0)} s`;
}

/** The checkpoint's grid in words: "4n + 1 frames at 16 fps". */
export function describeGrid(clip: ClipSpec): string {
  return `${clip.frame_step}n + ${clip.frame_offset} frames at ${Number(clip.fps.toFixed(2))} fps`;
}

/** "33 frames at 16 fps": what one chip will really run. */
export function describeClip(clip: ClipSpec, frames: number): string {
  return `${frames} frames at ${Number(clip.fps.toFixed(2))} fps`;
}

// -----------------------------------------------------------------------------------------------------------
// MiniMax H3: the exact size snap and the exact temporal lattice (Z-133)
//
// H3's manifest pins two rules the studio must not approximate (`native/manifests/h3_fl2va.json`):
// `size_snap: 16` - every side of a frame is a multiple of 16 pixels - and `frame_formula: [17, 5]`.
//
// **The lattice is `17n + 5`, and the ticket that opened this row had it written the other way round.** The
// manifest parser states the convention (`manifest.cpp`: "a pair [a, b] (frames = a * k + b)"), both engines
// implement it (`engine_bridge.snap_frames` -> `frame_offset + frame_step * steps`), and the reference
// pipeline enforces it on its own input (`minimax_h3/pipeline.py` L666: "must contain 17n+5 preprocessed
// frames", `(frames - 5) % 17`). Valid counts are 5, 22, 39, 56, 73, 90, 107, 124, ... - so the Z-133 ticket's
// "47f / 72f / 122f" were off-lattice and the engine would have rendered 56 / 73 / 124 instead, which is
// exactly the chip-versus-receipt disagreement the rack exists to prevent. The Lead's own 19:52 directive
// gives it away too: it writes "242f (~10.1 s / 243f target)", and 243 is the count that is on this lattice.
//
// So the studio never hardcodes an H3 count: the chips ask for a duration and `framesForSeconds` returns the
// count on the checkpoint's own grid (22 / 56 / 73 / 124 for 1 / 2 / 3 / 5 s). `snapH3Frames` and
// `isH3Frames` are the same rule, kept for the rack's own validation and for the probes.
//
// The sizes are the three the family is trained and measured at: 832x480 (its own 0.4 MP landscape shape),
// 1280x720 (the same 16:9 frame at HD) and 480x832 (the 9:16 phone frame). All six sides are multiples of 16.
// -----------------------------------------------------------------------------------------------------------

/** H3's resolution snap, in pixels (`size_snap` in the family manifest). */
export const H3_SIZE_SNAP = 16;

/**
 * H3's frame lattice, as the manifest means it: `frames = 17 * n + 5`. `frame_formula: [17, 5]` is (step,
 * offset), the order `manifest.cpp` documents and `engine_bridge.clip_spec` returns - not "17 + 5n".
 */
export const H3_FRAME_OFFSET = 5;
export const H3_FRAME_STEP = 17;

/** H3 renders at 24 fps, which is what turns a frame count into the duration on a chip. */
export const H3_FPS = 24;

/**
 * Engine families that obey the H3 rules above (the rack pins their shape and length; nothing else does).
 *
 * The list is not a guess: every family here declares `size_snap: 16` and `frame_formula: (17, 5)` in
 * `engine_bridge.FAMILY_SPECS`, and `probe_h3_rack.mjs` compares the two sets both ways - a family the engine
 * grids but the rack does not would silently lose its chips, and one the rack pins but the engine does not
 * would offer a lattice the run would round. `h3_fasth3_omni` joined with the Lead's 2026-10-29 19:30
 * dual-model directive (the 8-step VSA student): same grid, same 24 fps, no Veda predictor.
 */
export const H3_FAMILIES: readonly string[] = ["h3_eros", "h3_fl2va", "h3_fasth3_omni", "h3_fl2va_w4a8", "h3_fasth3_omni_w4a8", "h3_ref2va", "h3_ref2va_w4a8"];

/** True when `family` is one of the H3 families. */
export function isH3Family(family: string | null | undefined): boolean {
  return family !== null && family !== undefined && H3_FAMILIES.includes(family);
}

export interface SizePreset {
  /** The wire's own spelling, "832x480". */
  id: string;
  width: number;
  height: number;
  /** What the chip prints. */
  label: string;
  /** The aspect label the composer stores for this shape ("16:9", "9:16"). */
  aspect: string;
  title: string;
}

/**
 * The three shapes the H3 rack offers, widest first. Every side is a multiple of 16, which
 * `probe_h3_rack.mjs` checks against `H3_SIZE_SNAP` rather than trusting this table.
 */
export const H3_SIZE_PRESETS: readonly SizePreset[] = [
  {
    id: "1280x720",
    width: 1280,
    height: 720,
    label: "1280x720",
    aspect: "16:9",
    title: "HD landscape - the 16:9 frame at 0.9 MP",
  },
  {
    id: "832x480",
    width: 832,
    height: 480,
    label: "832x480",
    aspect: "16:9",
    title: "Landscape - the family's own 0.4 MP shape, the one the timings are measured at",
  },
  {
    id: "480x832",
    width: 480,
    height: 832,
    label: "480x832",
    aspect: "9:16",
    title: "Portrait - the 9:16 phone frame",
  },
];

/** A side snapped onto the 16 px grid (never below one snap). */export function snapTo16(value: number): number {
  if (!Number.isFinite(value)) return H3_SIZE_SNAP;
  return Math.max(H3_SIZE_SNAP, Math.round(value / H3_SIZE_SNAP) * H3_SIZE_SNAP);
}

/** A whole frame snapped onto the 16 px grid on both sides. */
export function snapShape(width: number, height: number): { width: number; height: number } {
  return { width: snapTo16(width), height: snapTo16(height) };
}

/** True when both sides are positive multiples of 16, i.e. a shape H3 will accept unrounded. */
export function isH3Shape(width: number, height: number): boolean {
  const ok = (v: number) => Number.isInteger(v) && v > 0 && v % H3_SIZE_SNAP === 0;
  return ok(width) && ok(height);
}

/** The preset with this id, or null. */
export function sizePresetById(id: string | null | undefined): SizePreset | null {
  if (!id) return null;
  return H3_SIZE_PRESETS.find((preset) => preset.id === id) ?? null;
}

/** The preset with exactly these pixels, or null (a snapped shape is not a preset until it matches one). */
export function sizePresetFor(width: number, height: number): SizePreset | null {
  return H3_SIZE_PRESETS.find((preset) => preset.width === width && preset.height === height) ?? null;
}

/** "832x480": the wire's spelling of a shape, for a chip and for a request. */
export function shapeId(width: number, height: number): string {
  return `${Math.round(width)}x${Math.round(height)}`;
}

/** Counts that read plausible and are off the lattice. Named so a probe can prove none of them is offered. */
export const H3_OFF_LATTICE_FRAMES: readonly number[] = [45];

/** True when `frames` is on the 17n + 5 lattice (5 itself included). */
export function isH3Frames(frames: number): boolean {
  if (!Number.isInteger(frames) || frames < H3_FRAME_OFFSET) return false;
  return (frames - H3_FRAME_OFFSET) % H3_FRAME_STEP === 0;
}

/**
 * The count the engine will render for `requested`: the smallest lattice count at or above it, never below the
 * minimum - the same round-up as `snapFrames` and `engine_bridge.snap_frames`, so the studio's figure and the
 * engine's cannot disagree. A request below the minimum lands on 5 (the first valid count).
 */
export function snapH3Frames(requested: number): number {
  if (!Number.isFinite(requested)) return H3_FRAME_OFFSET;
  const steps = Math.max(0, Math.ceil((requested - H3_FRAME_OFFSET) / H3_FRAME_STEP));
  return H3_FRAME_OFFSET + H3_FRAME_STEP * steps;
}



/** Playing time of a count at H3's rate, one decimal ("0.9 s", "5.1 s"). */
export function h3Seconds(frames: number): number {
  return Math.round((frames / H3_FPS) * 10) / 10;
}

// -----------------------------------------------------------------------------------------------------------
// Duration envelopes (Lead directive 2026-10-29 19:52)
//
// Each video family is rated for a clip length, and the chips must not offer past it: the FL2VA model is a
// heavy 50-block DiT with no sliding window (up to 5 s), the 8-step FastH3 Omni student is trained for single
// continuous wide-window clips (5 to 10 s), and LTX continues by sliding windows (up to 30 s). Before this the
// Composer offered "1 to 5 s" to every family, which quietly promised a 30 s LTX clip the chips could not name
// and never offered a 7 s FastH3 clip at all.
//
// An envelope is a list of TARGET DURATIONS, not frame counts. The count for each target comes from the
// checkpoint's own grid (`framesForSeconds`), so a chip can never name a count the engine would round - which
// is exactly what the frame tables this replaced did (see the note on the H3 lattice above).
// -----------------------------------------------------------------------------------------------------------

/** Longest clip each envelope is rated for, in seconds. */
export const H3_MAX_SECONDS = 5;
export const H3_FAST_MAX_SECONDS = 10;
export const LTX_MAX_SECONDS = 30;

/** Base H3 (FL2VA, Eros): up to 5 s. */
export const H3_TARGET_SECONDS = [1, 2, 3, 5] as const;
/** FastH3 Omni: 5 to 10 s - the student's envelope starts where the base model stops. */
export const H3_FAST_TARGET_SECONDS = [5, 7, 10] as const;
/** LTX 2.5 / 2.3: 5 to 30 s, continuing by sliding windows. */
export const LTX_TARGET_SECONDS = [5, 10, 15, 20, 25, 30] as const;

export type LengthEnvelopeId = "h3" | "h3fast" | "ltx" | "default";

export interface LengthEnvelope {
  id: LengthEnvelopeId;
  /** The envelope in words ("up to 5 s", "5 to 10 s"), for the deck's note. */
  span: string;
  /** Durations the chips ask for, in seconds; each becomes the count nearest on the checkpoint's own grid. */
  targets: readonly number[];
  /** The family's rated ceiling, in seconds; the engine's own longest clip on this card when `extendedTo` is set. */
  maxSeconds: number;
  /**
   * Set by `extendEnvelope` when the engine takes a longer clip of this model on this card than the family is rated for: the longest
   * clip it takes, in seconds. `span` still says the rating; `targets` and `maxSeconds` reach this length.
   */
  extendedTo?: number;
}

export const H3_ENVELOPE: LengthEnvelope = {
  id: "h3",
  span: "up to 5 s",
  targets: H3_TARGET_SECONDS,
  maxSeconds: H3_MAX_SECONDS,
};

export const H3_FAST_ENVELOPE: LengthEnvelope = {
  id: "h3fast",
  span: "5 to 10 s",
  targets: H3_FAST_TARGET_SECONDS,
  maxSeconds: H3_FAST_MAX_SECONDS,
};

export const LTX_ENVELOPE: LengthEnvelope = {
  id: "ltx",
  span: "up to 30 s",
  targets: LTX_TARGET_SECONDS,
  maxSeconds: LTX_MAX_SECONDS,
};

/** Every other video family: the shared 1..5 s list, unchanged. */
export const DEFAULT_ENVELOPE: LengthEnvelope = {
  id: "default",
  span: "1 to 5 s",
  targets: CLIP_PRESET_SECONDS,
  maxSeconds: CLIP_MAX_SECONDS,
};

/** The envelope a family is rated for. Unknown and still families get the default. (Their line's name for this was `ratedEnvelopeFor`; ours' components call `lengthEnvelopeFor`, so both names answer.) */
export function ratedEnvelopeFor(family: string | null | undefined): LengthEnvelope {
  if (family === "h3_fasth3_omni" || family === "h3_fasth3_omni_w4a8") return H3_FAST_ENVELOPE;
  if (family === "h3_fl2va" || family === "h3_eros" || family === "h3_fl2va_w4a8" || family === "h3_ref2va" || family === "h3_ref2va_w4a8") return H3_ENVELOPE;
  if (typeof family === "string" && family.startsWith("ltx")) return LTX_ENVELOPE;
  return DEFAULT_ENVELOPE;
}

/** Lengths offered past a family's rating when the engine takes them (the longest clip the engine takes is always offered too). */
export const EXTENDED_TARGET_SECONDS = [7, 10, 15, 20, 25, 30] as const;

/**
 * The envelope as this card makes it. The chips and the box follow the family's RATING (what the model was trained for), and a card's engine can take a
 * longer clip than that: the W4A8 and NVFP4 MiniMax H3 checkpoints are rated "up to 5 s" and the engine takes 9 to 13 s of them on a 16 GB card (owner
 * msg-54: "Length says 5s for h3 models even with w4a8"). `limitSeconds` is the longest clip the engine takes of this model at this size
 * (`nativeLimitSeconds`: the gateway's own rule, the one that routes a job). When it is above the rating the envelope reaches it, with the usual lengths
 * in between and the limit itself as the last chip; a limit at or below the rating changes nothing, and neither does no answer (the rating stands).
 */
export function extendEnvelope(envelope: LengthEnvelope, limitSeconds: number | null | undefined): LengthEnvelope {
  if (typeof limitSeconds !== "number" || !Number.isFinite(limitSeconds)) return envelope;
  // four decimals, as the composer stores a duration, so the ceiling the box checks is the value a chip stores
  const ceiling = Math.round(limitSeconds * 10000) / 10000;
  if (ceiling <= envelope.maxSeconds + 1e-9) return envelope;
  const between = EXTENDED_TARGET_SECONDS.filter((seconds) => seconds > envelope.maxSeconds + 1e-9 && seconds < ceiling - 0.5);
  return { ...envelope, targets: [...envelope.targets, ...between, ceiling], maxSeconds: ceiling, extendedTo: ceiling };
}

/**
 * The envelope the chips and the box use for a family: its rating, reaching as far as the engine takes a clip on this card when that is longer
 * (`limitSeconds`, see `extendEnvelope`).
 */
export function lengthEnvelopeFor(family: string | null | undefined, limitSeconds?: number | null): LengthEnvelope {
  return extendEnvelope(ratedEnvelopeFor(family), limitSeconds);
}

/** A length for a chip or a range: "5", "9.4", "11.5", "13" - one decimal at most, and no ".0". */
export function lengthLabel(seconds: number): string {
  return String(Number(seconds.toFixed(1)));
}

/** True when `frames` is a count this clip grid will render as-is (the engine would not round it). */
export function isOnClipGrid(clip: ClipSpec, frames: number): boolean {
  if (!Number.isFinite(frames) || frames < clip.min_frames) return false;
  const step = clip.frame_step > 0 ? clip.frame_step : 1;
  return Math.abs((frames - clip.frame_offset) % step) < 1e-9;
}


/** One row of the Length chips: a frame count the engine will render, and the duration that names it. */
export interface ClipOption {
  /** Frames the engine renders for this row. */
  frames: number;
  /** The duration the composer stores when the row is picked (the row's own frames / fps). */
  preset: number;
  /** Playing time of `frames`, which is the duration asked for only when the grid allows it. */
  seconds: number;
}

/**
 * The offered duration nearest to `seconds` on the shared 1..5 s list. The default envelope's helper, kept for
 * the families that have no envelope of their own; a family with one goes through `clipChoice`, which reads the
 * envelope's own rows. A stored value from an older build lands on one of them.
 */
export function nearestPresetSeconds(seconds: number): number {
  if (!Number.isFinite(seconds)) return DEFAULT_CLIP_SECONDS;
  let best: number = CLIP_PRESET_SECONDS[0];
  for (const preset of CLIP_PRESET_SECONDS) {
    if (Math.abs(preset - seconds) < Math.abs(best - seconds)) best = preset;
  }
  return best;
}

/** A duration stored to four decimals, so a chip's 172/24 does not carry float noise into the composer. */
function storedSeconds(seconds: number): number {
  return Math.round(seconds * 10000) / 10000;
}

/**
 * A duration the composer may store. Since the envelopes, the chips offer lengths that are not on the shared
 * 1..5 s list (FastH3's 7.2 s, LTX's 30 s), so snapping to that list would turn a 7.2 s choice into 5 s and
 * change the clip under the user. The value is clamped to a sane range instead; `clipChoice` is what turns it
 * back into a frame count on the family's own grid, so a stale value from another family still resolves to
 * something the chip can name.
 */
export function normalizeClipSeconds(seconds: number): number {
  if (!Number.isFinite(seconds) || seconds <= 0) return DEFAULT_CLIP_SECONDS;
  return storedSeconds(Math.min(60, Math.max(0.5, seconds)));
}

/**
 * The rows the Length chips offer for a checkpoint of `family`, shortest first.
 *
 * Every family lists the durations its envelope is rated for, each turned into the count nearest on that
 * checkpoint's own grid - so the H3 row reads 22 / 56 / 73 / 124 (17n + 5) and never a count the engine would
 * round. Two durations that land on the same count collapse into one row, keeping the shorter duration.
 */
export function clipOptions(clip: ClipSpec, family?: string | null, limitSeconds?: number | null): ClipOption[] {
  const envelope = lengthEnvelopeFor(family, limitSeconds);
  const rows = new Map<number, ClipOption>();
  for (const target of envelope.targets) {
    // the count this checkpoint will really render for that duration: nearest on its own grid, never rounded
    // by the engine afterwards, because it is already the engine's own count
    const frames = framesForSeconds(clip, target);
    if (rows.has(frames)) continue;
    rows.set(frames, { frames, preset: target, seconds: clipSeconds(clip, frames) });
  }
  return [...rows.values()].sort((a, b) => a.frames - b.frames);
}

/**
 * The row a stored duration picks, and the frames it runs: the one place the chips and the request agree.
 * The nearest row by playing time, so a duration that is not on the family's envelope (a 2 s choice carried
 * over from a Wan run to an LTX one, whose shortest clip is 5 s) lands on the closest length it can actually
 * render instead of being rounded into something the chip never named.
 */
export function clipChoice(clip: ClipSpec, seconds: number, family?: string | null, limitSeconds?: number | null): ClipOption {
  const rows = clipOptions(clip, family, limitSeconds);
  const wanted = Number.isFinite(seconds) ? seconds : DEFAULT_CLIP_SECONDS;
  // A length inside the family's envelope is honoured as asked, on the family's own grid: the chips are only the common
  // lengths, and the Length box (owner msg-35) asks for any other. Outside the envelope (a stale value from another
  // family) it falls to the nearest row, as it always did.
  const custom = customChoice(clip, wanted, family, limitSeconds);
  if (custom !== null) return custom;
  let best = rows[0];
  for (const row of rows) {
    if (Math.abs(row.seconds - wanted) < Math.abs(best.seconds - wanted)) best = row;
  }
  return best;
}

// -----------------------------------------------------------------------------------------------------------
// The Length box (owner msg-35: "only presets available in 5 second increments")
//
// The chips name the common lengths of a family's envelope (LTX: 5, 10, 15 ... 30 s). The box takes any length inside the same
// envelope, from the shortest chip to the rated ceiling, and runs the count nearest to it on the checkpoint's own grid - the same
// rule the chips use, so a typed 7 s on LTX is 169 frames (7.04 s) and the page says so before the run.
// -----------------------------------------------------------------------------------------------------------

/** The span the Length box accepts for a family: its envelope, from the shortest chip to the rated ceiling. */
export function lengthRange(family?: string | null, limitSeconds?: number | null): { min: number; max: number } {
  const envelope = lengthEnvelopeFor(family, limitSeconds);
  return { min: envelope.targets[0], max: envelope.maxSeconds };
}

/**
 * The length `seconds` asks for when it lies inside the family's envelope, else null. The count is the grid's nearest to the
 * duration (never past the one the ceiling itself names), and `preset` is the duration as asked so it survives a round trip
 * through the composer.
 */
export function customChoice(clip: ClipSpec, seconds: number, family?: string | null, limitSeconds?: number | null): ClipOption | null {
  if (!Number.isFinite(seconds)) return null;
  const range = lengthRange(family, limitSeconds);
  if (seconds < range.min - 1e-9 || seconds > range.max + 1e-9) return null;
  const frames = framesForSeconds(clip, seconds);
  return { frames, preset: storedSeconds(seconds), seconds: clipSeconds(clip, frames) };
}

/** Seconds from what the box holds: "7", "7.5", "7,5" and "7 s" all read; anything else is null. */
export function parseTypedSeconds(text: string): number | null {
  const cleaned = text.trim().toLowerCase().replace(/\s*s(ec(onds?)?)?$/, "").replace(",", ".");
  if (!/^\d+(\.\d+)?$/.test(cleaned) && !/^\.\d+$/.test(cleaned)) return null;
  const value = Number(cleaned);
  return Number.isFinite(value) ? value : null;
}

/**
 * What the box commits: the typed length held inside the family's envelope (a 40 s ask on LTX is the 30 s ceiling, a 1 s ask the
 * 5 s floor), as a count on the grid. Null for text that is not a number, so the box can put the old value back.
 */
export function typedChoice(clip: ClipSpec, text: string, family?: string | null, limitSeconds?: number | null): ClipOption | null {
  const typed = parseTypedSeconds(text);
  if (typed === null) return null;
  const range = lengthRange(family, limitSeconds);
  return customChoice(clip, Math.min(range.max, Math.max(range.min, typed)), family, limitSeconds);
}
