/**
 * The mask operations drawn into pixels: what goes to the engine. The screen shows the same operations as
 * vector paths (`MaskLayer`); both read the path string from `strokePathData` and the brush from
 * `brushWidth` / `brushFeather`, so what is painted is what is exported.
 *
 * The mask is opaque grey: black = keep, white = repaint, soft where the brush was soft. An eraser stroke
 * paints black back, and Invert is a white fill in the `difference` blend, which swaps black and white.
 * (Soft rims use the canvas blur filter; a browser without it exports them hard.)
 */
import { brushFeather, brushWidth, liveOps, maskSize, strokePathData, type MaskOp } from "./maskOps";

/** A blur below this many canvas px changes nothing visible. */
const MIN_BLUR_PX = 0.2;

/** Paint `ops` on a canvas context of `width` x `height`; `scale` maps picture px to canvas px. */
export function paintMask(
  ctx: CanvasRenderingContext2D, ops: readonly MaskOp[], width: number, height: number, scale: number,
): void {
  ctx.save();
  ctx.globalCompositeOperation = "source-over";
  ctx.filter = "none";
  ctx.fillStyle = "#000";
  ctx.fillRect(0, 0, width, height);
  ctx.lineCap = "round";
  ctx.lineJoin = "round";
  for (const op of liveOps(ops)) {
    if (op.kind === "invert") {
      ctx.globalCompositeOperation = "difference";
      ctx.fillStyle = "#fff";
      ctx.fillRect(0, 0, width, height);
      ctx.globalCompositeOperation = "source-over";
      continue;
    }
    if (op.kind !== "stroke" || op.points.length === 0) continue;
    const blur = brushFeather(op.size, op.hardness) * scale;
    ctx.filter = blur >= MIN_BLUR_PX ? `blur(${blur.toFixed(2)}px)` : "none";
    ctx.strokeStyle = op.erase ? "#000" : "#fff";
    ctx.lineWidth = brushWidth(op.size, op.hardness) * scale;
    ctx.stroke(new Path2D(strokePathData(op.points, scale)));
  }
  ctx.restore();
}

/**
 * The finished mask for a picture of `pictureWidth` x `pictureHeight`, at most `maxEdge` px on the longer
 * side. Null when the browser gives no 2D context.
 */
export function rasterizeMask(
  ops: readonly MaskOp[], pictureWidth: number, pictureHeight: number, maxEdge: number,
): HTMLCanvasElement | null {
  const { width, height } = maskSize(pictureWidth, pictureHeight, maxEdge);
  const canvas = document.createElement("canvas");
  canvas.width = width;
  canvas.height = height;
  const ctx = canvas.getContext("2d", { willReadFrequently: true });
  if (!ctx) return null;
  paintMask(ctx, ops, width, height, width / pictureWidth);
  return canvas;
}
