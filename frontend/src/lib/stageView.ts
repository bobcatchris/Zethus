/**
 * Zoom and pan of a still on the Stage. The picture is laid out as before (`useFit` sizes a box that hugs the
 * stage frame); zooming scales that box inside the frame, so scale 1 is "fit" and the box is the content the
 * geometry of `maskView.ts` works on. Pure, so the rules can be probed on their own (tools/ops/probe_shell.mjs).
 */
import { clampView, panBy, pinchView, zoomAt, zoomTo, type MaskView, type Pinch, type Size } from "@/lib/maskView";

/** Deepest zoom, as a multiple of the fitted size. */
export const STAGE_MAX_ZOOM = 12;
/** One press of the zoom buttons or keys. */
export const STAGE_ZOOM_STEP = 1.25;
/** Zoom of a double click on a picture whose own pixels are no bigger than the fitted box. */
export const STAGE_DOUBLE_CLICK_ZOOM = 2.5;

const LIMITS = { min: 1, max: STAGE_MAX_ZOOM };
/** A scale this close to 1 counts as fitted. */
const FIT_EPSILON = 0.001;

/** The picture as it is laid out without zoom: fitted and centred. */
export function restView(viewport: Size, box: Size): MaskView {
  return clampView({ scale: 1, x: 0, y: 0 }, viewport, box);
}

/** Is the picture zoomed in past its fitted size? */
export function isZoomed(view: MaskView): boolean {
  return view.scale > 1 + FIT_EPSILON;
}

/** The view scale that shows one picture pixel per screen pixel, or null when the picture's own size is unknown. */
export function actualScale(box: Size, natural: Size | null): number | null {
  if (natural === null || !(natural.width > 0) || !(box.width > 0)) return null;
  return natural.width / box.width;
}

/** The zoom as the percentage of the picture's own pixels on screen (100 = one to one), or null when unknown. */
export function zoomPercent(view: MaskView, box: Size, natural: Size | null): number | null {
  const actual = actualScale(box, natural);
  return actual === null ? null : Math.round((view.scale / actual) * 100);
}

/** One step in (+1) or out (-1) around the middle of the viewport. */
export function stepZoom(view: MaskView, direction: 1 | -1, viewport: Size, box: Size): MaskView {
  const factor = direction === 1 ? STAGE_ZOOM_STEP : 1 / STAGE_ZOOM_STEP;
  return zoomAt(view, factor, { x: viewport.width / 2, y: viewport.height / 2 }, LIMITS, viewport, box);
}

/** Zoom by `factor` keeping the point under `anchor` (viewport pixels) where it is. */
export function zoomBy(view: MaskView, factor: number, anchor: { x: number; y: number }, viewport: Size, box: Size): MaskView {
  return zoomAt(view, factor, anchor, LIMITS, viewport, box);
}

/** One to one: the picture's own pixels on the screen's. Stays fitted when the picture is smaller than its box. */
export function zoomToActual(view: MaskView, viewport: Size, box: Size, natural: Size | null): MaskView {
  const actual = actualScale(box, natural);
  return actual === null ? restView(viewport, box) : zoomTo(view, actual, LIMITS, viewport, box);
}

/** The double click: zoomed in goes back to fit; fitted goes in at one to one, or 2.5x when that is hardly a step. */
export function toggleZoom(
  view: MaskView, anchor: { x: number; y: number }, viewport: Size, box: Size, natural: Size | null
): MaskView {
  if (isZoomed(view)) return restView(viewport, box);
  const actual = actualScale(box, natural);
  const target = actual !== null && actual > 1.2 ? actual : STAGE_DOUBLE_CLICK_ZOOM;
  return zoomAt(view, target / view.scale, anchor, LIMITS, viewport, box);
}

/** Drag the picture; a fitted one stays where it is. */
export function dragView(view: MaskView, dx: number, dy: number, viewport: Size, box: Size): MaskView {
  return isZoomed(view) ? panBy(view, dx, dy, viewport, box) : view;
}

/** Two fingers moved: zoom and pan follow them. */
export function pinchStage(view: MaskView, from: Pinch, to: Pinch, viewport: Size, box: Size): MaskView {
  return pinchView(view, from, to, LIMITS, viewport, box);
}

/** The view after the frame or the picture changed size: a zoomed picture stays where it can be seen, a fitted one re-centres. */
export function keepView(view: MaskView, viewport: Size, box: Size): MaskView {
  return isZoomed(view) ? clampView(view, viewport, box) : restView(viewport, box);
}
