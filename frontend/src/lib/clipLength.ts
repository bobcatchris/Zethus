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
