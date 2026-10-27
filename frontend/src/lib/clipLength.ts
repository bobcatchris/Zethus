// Clip length: the frame counts a video checkpoint can render, and the presets
// the inspector's Length chips offer.
//
// Every video family renders on its own frame grid (Wan 2.2 takes 4k + 1
// frames at 16 fps, LTX 8k + 1, MiniMax H3 17k + 5 at 24 fps) and is asked
// for a clip by frames, not seconds. The gateway lists the grid with each
// video checkpoint (GET /api/v1/models -> `clip`). This file turns a length
// into the count the engine will actually render, with the same round-up as
// engine_bridge.snap_frames (tools/ops/probe_clip_length.py compares the two),
// so the chip always names what will run and a request never needs rounding.
import type { ClipSpec } from "@/types/zethus";

/** Lengths (in frames) the chip offers; each is rounded up onto the checkpoint's grid. */
export const CLIP_PRESET_FRAMES = [5, 17, 33, 65] as const;

/** Length a fresh workspace asks for: about 2 s on the 16 fps family, 1.4 s on the 24 fps ones. */
export const DEFAULT_CLIP_FRAMES = 33;

/** Smallest valid frame count that is at least `requested` (never below the checkpoint's minimum). */
export function snapFrames(clip: ClipSpec, requested: number): number {
  const wanted = Number.isFinite(requested) ? Math.round(requested) : DEFAULT_CLIP_FRAMES;
  const steps = Math.max(1, Math.ceil((wanted - clip.frame_offset) / clip.frame_step));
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

export interface ClipOption {
  /** Frames the engine renders for this row. */
  frames: number;
  /** The preset the composer stores when the row is picked (the closest one to `frames`). */
  request: number;
  seconds: number;
}

/**
 * The presets snapped onto one checkpoint's grid, shortest first. Presets that
 * land on the same count (5 and 17 are both 17 frames on LTX) collapse into
 * one row. Snapping only rounds up, so the largest of them is the one nearest
 * the row's frame count: picking "17 frames" stores 17, which is also 17 on
 * the next family rather than the shortest clip it can make.
 */
export function clipOptions(clip: ClipSpec): ClipOption[] {
  const rows = new Map<number, ClipOption>();
  for (const request of [...CLIP_PRESET_FRAMES].sort((a, b) => a - b)) {
    const frames = snapFrames(clip, request);
    rows.set(frames, { frames, request, seconds: clipSeconds(clip, frames) });
  }
  return [...rows.values()].sort((a, b) => a.frames - b.frames);
}
