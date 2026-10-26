/**
 * The inpaint mask as a list of operations, not a picture.
 *
 * The mask is a black field with white where the picture should be repainted. Every brush stroke, eraser
 * stroke, invert and clear is one operation in picture pixels, so the screen draws it as vector paths that
 * stay crisp at any zoom, undo is dropping the last operation, and the file that goes to the engine is
 * rasterised from the same list at whatever size is wanted (`maskRaster.ts`).
 *
 * Pure helpers, shared by the editor and its probe (`tools/ops/probe_mask_ops.mjs`).
 */

/** A point in the picture's own pixels (not the screen's), so a stroke stays put at any zoom. */
export type MaskPoint = readonly [number, number];

export interface StrokeOp {
  kind: "stroke";
  /** An eraser stroke paints the keep colour (black) back over the mask. */
  erase: boolean;
  /** Brush diameter in picture px: the size on screen when the stroke began, divided by the zoom. */
  size: number;
  /** 0..100. 100 is a hard edge; lower values feather the rim. */
  hardness: number;
  points: MaskPoint[];
}

export type MaskOp = StrokeOp | { kind: "invert" } | { kind: "clear" };

/**
 * Ratio between the width of a brush's soft rim and the blur that draws it. A linear ramp has a 10-90 %
 * width of 0.8 of its length and a Gaussian one of 2.563 sigma, so sigma = 0.312 x the rim width.
 */
export const FEATHER_RATIO = 0.31;

function clamp(value: number, low: number, high: number): number {
  if (!Number.isFinite(value)) return low;
  return Math.min(high, Math.max(low, value));
}

/** What has been done to the mask, and what an undo took back. */
export interface MaskHistory {
  ops: MaskOp[];
  redo: MaskOp[];
}

export const EMPTY_HISTORY: MaskHistory = { ops: [], redo: [] };

/** A new operation: whatever an undo had taken back can no longer be redone. */
export function commitOp(history: MaskHistory, op: MaskOp): MaskHistory {
  return { ops: [...history.ops, op], redo: [] };
}

export function undoOp(history: MaskHistory): MaskHistory {
  const last = history.ops[history.ops.length - 1];
  if (!last) return history;
  return { ops: history.ops.slice(0, -1), redo: [...history.redo, last] };
}

export function redoOp(history: MaskHistory): MaskHistory {
  const next = history.redo[history.redo.length - 1];
  if (!next) return history;
  return { ops: [...history.ops, next], redo: history.redo.slice(0, -1) };
}

/** The operations that shape the mask: a Clear throws away everything before it. */
export function liveOps(ops: readonly MaskOp[]): readonly MaskOp[] {
  for (let i = ops.length - 1; i >= 0; i--) {
    if (ops[i].kind === "clear") return ops.slice(i + 1);
  }
  return ops;
}

/**
 * Can the mask hold anything? `false` means certainly empty. `true` means it may: an eraser stroke
 * can still wipe out the paint, which only the finished raster can tell.
 */
export function mayHavePaint(ops: readonly MaskOp[]): boolean {
  let inverts = 0;
  for (const op of liveOps(ops)) {
    if (op.kind === "invert") inverts += 1;
    else if (op.kind === "stroke" && !op.erase) return true;
  }
  return inverts % 2 === 1;
}

/**
 * Width of the stroked path that draws a brush. A brush of diameter `size` is solid out to
 * `hardness` % of its radius and fades linearly to the rim; the path is as wide as the 50 % point
 * of that fade, and `brushFeather` blurs it into the same ramp.
 */
export function brushWidth(size: number, hardness: number): number {
  return (size / 2) * (1 + clamp(hardness, 0, 100) / 100);
}

/** Gaussian sigma, in the same px as `size`, that softens a stroke of `brushWidth` into the brush's rim. */
export function brushFeather(size: number, hardness: number): number {
  const rim = (size / 2) * (1 - clamp(hardness, 0, 100) / 100);
  return rim * FEATHER_RATIO;
}

function fixed(value: number): string {
  return (Math.round(value * 100) / 100).toString();
}

/**
 * SVG path data for a stroke. Points are joined through their midpoints with quadratic curves, so a
 * hand-drawn stroke is smooth instead of a polyline. A canvas draws the very same string through
 * `Path2D`, which is what keeps the screen and the exported mask identical. `scale` maps the points to
 * another pixel grid (the exported mask's) without touching the stroke.
 */
export function strokePathData(points: readonly MaskPoint[], scale = 1): string {
  const n = points.length;
  if (n === 0) return "";
  const at = (i: number): string => `${fixed(points[i][0] * scale)} ${fixed(points[i][1] * scale)}`;
  if (n === 1) return `M${at(0)}h0.01`; // a zero-length stroke with round caps is a dot
  if (n === 2) return `M${at(0)}L${at(1)}`;
  let d = `M${at(0)}`;
  for (let i = 1; i < n - 1; i++) {
    const mx = ((points[i][0] + points[i + 1][0]) / 2) * scale;
    const my = ((points[i][1] + points[i + 1][1]) / 2) * scale;
    d += `Q${at(i)} ${fixed(mx)} ${fixed(my)}`;
  }
  return `${d}L${at(n - 1)}`;
}

/**
 * Add a point to a stroke unless it is closer than `minGap` (picture px) to the last one, so a slow
 * drag does not pile up hundreds of identical points. Returns whether the point was kept.
 */
export function pushPoint(points: MaskPoint[], point: MaskPoint, minGap: number): boolean {
  const last = points[points.length - 1];
  if (last && Math.hypot(point[0] - last[0], point[1] - last[1]) < minGap) return false;
  points.push(point);
  return true;
}

/** Pixel size of the exported mask: the picture's, scaled down so the longer edge is at most `maxEdge`. */
export function maskSize(width: number, height: number, maxEdge: number): { width: number; height: number } {
  const longest = Math.max(width, height, 1);
  const scale = Math.min(1, maxEdge / longest);
  return { width: Math.max(1, Math.round(width * scale)), height: Math.max(1, Math.round(height * scale)) };
}

/** True when no pixel of an exported mask (canvas RGBA bytes, grey) is white enough to repaint. */
export function rasterIsEmpty(rgba: ArrayLike<number>, threshold = 16): boolean {
  for (let i = 0; i < rgba.length; i += 4) {
    if (rgba[i] > threshold) return false;
  }
  return true;
}