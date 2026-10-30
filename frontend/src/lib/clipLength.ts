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

/** The offered duration nearest to `seconds` (a stored value from an older build lands on one of them). */
export function nearestPresetSeconds(seconds: number): number {
  if (!Number.isFinite(seconds)) return DEFAULT_CLIP_SECONDS;
  let best: number = CLIP_PRESET_SECONDS[0];
  for (const preset of CLIP_PRESET_SECONDS) {
    if (Math.abs(preset - seconds) < Math.abs(best - seconds)) best = preset;
  }
  return best;
}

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

export interface ClipOption {
  /** Frames the engine renders for this row. */
  frames: number;
  /** The duration the composer stores when the row is picked (one of `CLIP_PRESET_SECONDS`). */
  preset: number;
  /** Playing time of `frames`, which is the duration asked for only when the grid allows it. */
  seconds: number;
}

/**
 * The presets snapped onto one checkpoint's grid, shortest first. Two durations that land on the same
 * count collapse into one row (on a 24 fps 8n + 1 family, 1 s and 2 s are 25 and 49 frames, so they do
 * not); the row keeps the shorter duration, which is the one a click should store.
 */
export function clipOptions(clip: ClipSpec): ClipOption[] {
  const rows = new Map<number, ClipOption>();
  for (const preset of CLIP_PRESET_SECONDS) {
    const frames = framesForSeconds(clip, preset);
    if (rows.has(frames)) continue;
    rows.set(frames, { frames, preset, seconds: clipSeconds(clip, frames) });
  }
  return [...rows.values()].sort((a, b) => a.frames - b.frames);
}

/** The row a stored duration picks, and the frames it runs: the one place the chips and the request agree. */
export function clipChoice(clip: ClipSpec, seconds: number): ClipOption {
  const preset = nearestPresetSeconds(seconds);
  const frames = framesForSeconds(clip, preset);
  return { frames, preset, seconds: clipSeconds(clip, frames) };
}

// -----------------------------------------------------------------------------------------------------------
// MiniMax H3: the exact size snap and the exact temporal lattice (Z-133)
//
// H3's manifest pins two rules the studio must not approximate (`native/manifests/h3_fl2va.json`):
// `size_snap: 16` - every side of a frame is a multiple of 16 pixels - and `frame_formula: [17, 5]`, i.e.
// a clip is `17 + 5k` frames. The second one is the trap: 45 frames reads like "two seconds" and is not on
// the lattice (45 - 17 = 28, not divisible by 5), so an H3 run asked for it would be rounded by the engine
// to something else and the receipt would disagree with the chip. The rack offers only counts it can prove
// are on the lattice, and `snapH3Frames` refuses to invent one.
//
// The sizes are the three the family is trained and measured at: 832x480 (its own 0.4 MP landscape shape),
// 1280x720 (the same 16:9 frame at HD) and 480x832 (the 9:16 phone frame). All six sides are multiples of 16.
// -----------------------------------------------------------------------------------------------------------

/** H3's resolution snap, in pixels (`size_snap` in the family manifest). */
export const H3_SIZE_SNAP = 16;

/** H3's frame lattice: `frame_offset` and `frame_step` of `frame_formula: [17, 5]`. */
export const H3_FRAME_OFFSET = 17;
export const H3_FRAME_STEP = 5;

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
export const H3_FAMILIES: readonly string[] = ["h3_eros", "h3_fl2va", "h3_fasth3_omni"];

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

/** A side snapped onto the 16 px grid (never below one snap). */
export function snapTo16(value: number): number {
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

/** A frame count on the 17 + 5k lattice, for a chip. */
export interface FramePreset {
  frames: number;
  /** Playing time at H3's 24 fps, rounded to a tenth: what the chip prints next to the count. */
  seconds: number;
  label: string;
}

/**
 * The four lengths the rack offers. They are the counts an H3 run is measured at, and each is on the
 * lattice: 22 = 17 + 5, 47 = 17 + 30, 72 = 17 + 55, 122 = 17 + 105. 45 is deliberately absent - it is
 * not on the lattice, and offering it is how a chip and the engine come to disagree.
 */
export const H3_FRAME_PRESETS: readonly FramePreset[] = [
  { frames: 22, seconds: 0.9, label: "22f" },
  { frames: 47, seconds: 2.0, label: "47f" },
  { frames: 72, seconds: 3.0, label: "72f" },
  { frames: 122, seconds: 5.1, label: "122f" },
];

/** Counts that read plausible and are off the lattice. Named so a probe can prove none of them is offered. */
export const H3_OFF_LATTICE_FRAMES: readonly number[] = [45];

/** True when `frames` is on the 17 + 5k lattice (17 itself included). */
export function isH3Frames(frames: number): boolean {
  if (!Number.isInteger(frames) || frames < H3_FRAME_OFFSET) return false;
  return (frames - H3_FRAME_OFFSET) % H3_FRAME_STEP === 0;
}

/**
 * The nearest count on the lattice to `requested` (ties go up, which is the longer clip). A request below
 * the minimum lands on 17. This is the studio's own reading of the formula; the engine still rounds, and
 * the point of snapping here is that it never has to.
 */
export function snapH3Frames(requested: number): number {
  if (!Number.isFinite(requested)) return H3_FRAME_OFFSET;
  const steps = Math.round((requested - H3_FRAME_OFFSET) / H3_FRAME_STEP);
  return H3_FRAME_OFFSET + H3_FRAME_STEP * Math.max(0, steps);
}

/** The preset with exactly this count, or null. */
export function framePresetFor(frames: number | null | undefined): FramePreset | null {
  if (frames === null || frames === undefined) return null;
  return H3_FRAME_PRESETS.find((preset) => preset.frames === frames) ?? null;
}

/** "22f · 0.9 s": the count and what it plays for. */
export function framePresetLabel(preset: FramePreset): string {
  return `${preset.label} · ${formatSeconds(preset.seconds)}`;
}

/** Playing time of a count at H3's rate, one decimal ("0.9 s", "5.1 s"). */
export function h3Seconds(frames: number): number {
  return Math.round((frames / H3_FPS) * 10) / 10;
}
