/**
 * Zoom and pan of the mask editor's viewport: where the picture sits on screen and how large it is drawn.
 * `screen = picture x scale + (x, y)`, in viewport pixels. Pure helpers, shared by the editor and its probe.
 */

export interface MaskView {
  /** Screen px per picture px. */
  scale: number;
  x: number;
  y: number;
}

export interface Size {
  width: number;
  height: number;
}

/** Empty margin around the fitted picture, in viewport px. */
const FIT_MARGIN = 24;
/** A small picture is enlarged to fill the viewport, but never past this many screen px per picture px. */
const FIT_CAP = 2;
/** How far a zoomed picture can be dragged past the viewport edge, so its borders can be brought to the middle. */
const SLACK = 48;
/** Deepest zoom, as a multiple of the fitted size, and its floor in screen px per picture px. */
const MAX_ZOOM_OVER_FIT = 16;
const MAX_ZOOM_FLOOR = 8;

function clamp(value: number, low: number, high: number): number {
  if (!Number.isFinite(value)) return low;
  return Math.min(high, Math.max(low, value));
}

/** Scale at which the whole picture is visible inside the viewport. */
export function fitScale(viewport: Size, content: Size): number {
  if (!(content.width > 0) || !(content.height > 0)) return 1;
  const w = Math.max(1, viewport.width - 2 * FIT_MARGIN);
  const h = Math.max(1, viewport.height - 2 * FIT_MARGIN);
  return Math.min(w / content.width, h / content.height, FIT_CAP);
}

/** The scales the user can zoom between: from fitted to deep enough to paint single pixels. */
export function zoomLimits(fit: number): { min: number; max: number } {
  return { min: fit, max: Math.max(fit * MAX_ZOOM_OVER_FIT, MAX_ZOOM_FLOOR) };
}

/** Keep the picture where it can be seen: centred while it is smaller than the viewport, draggable to its edges otherwise. */
export function clampView(view: MaskView, viewport: Size, content: Size): MaskView {
  const scaledW = content.width * view.scale;
  const scaledH = content.height * view.scale;
  const x = scaledW <= viewport.width ? (viewport.width - scaledW) / 2 : clamp(view.x, viewport.width - scaledW - SLACK, SLACK);
  const y = scaledH <= viewport.height ? (viewport.height - scaledH) / 2 : clamp(view.y, viewport.height - scaledH - SLACK, SLACK);
  return { scale: view.scale, x, y };
}

/** The picture fitted and centred. */
export function fitView(viewport: Size, content: Size): MaskView {
  return clampView({ scale: fitScale(viewport, content), x: 0, y: 0 }, viewport, content);
}

/** Zoom by `factor` around a viewport point, which stays under the cursor. */
export function zoomAt(
  view: MaskView, factor: number, anchor: { x: number; y: number },
  limits: { min: number; max: number }, viewport: Size, content: Size,
): MaskView {
  const scale = clamp(view.scale * (Number.isFinite(factor) && factor > 0 ? factor : 1), limits.min, limits.max);
  const k = scale / view.scale;
  return clampView(
    { scale, x: anchor.x - (anchor.x - view.x) * k, y: anchor.y - (anchor.y - view.y) * k },
    viewport, content,
  );
}

/** Zoom to an absolute scale around the middle of the viewport (the toolbar's 1:1 and fit buttons). */
export function zoomTo(
  view: MaskView, scale: number, limits: { min: number; max: number }, viewport: Size, content: Size,
): MaskView {
  return zoomAt(view, scale / view.scale, { x: viewport.width / 2, y: viewport.height / 2 }, limits, viewport, content);
}

/** Drag the picture by a screen delta. */
export function panBy(view: MaskView, dx: number, dy: number, viewport: Size, content: Size): MaskView {
  return clampView({ scale: view.scale, x: view.x + dx, y: view.y + dy }, viewport, content);
}

/** Two fingers on the screen: the midpoint between them and the distance, in the units of the points given. */
export interface Pinch {
  x: number;
  y: number;
  distance: number;
}

export function pinchOf(a: { x: number; y: number }, b: { x: number; y: number }): Pinch {
  return { x: (a.x + b.x) / 2, y: (a.y + b.y) / 2, distance: Math.hypot(a.x - b.x, a.y - b.y) };
}

/**
 * Two fingers moved from `from` to `to` and the picture follows them: the distance between them sets the
 * zoom, and the point of the picture that was under the old midpoint ends up under the new one. So a pure
 * pinch zooms in place and two fingers sliding together pan.
 */
export function pinchView(
  view: MaskView, from: Pinch, to: Pinch,
  limits: { min: number; max: number }, viewport: Size, content: Size,
): MaskView {
  if (!(from.distance > 0) || !(to.distance > 0)) return panBy(view, to.x - from.x, to.y - from.y, viewport, content);
  const scale = clamp(view.scale * (to.distance / from.distance), limits.min, limits.max);
  const k = scale / view.scale;
  return clampView(
    { scale, x: to.x - (from.x - view.x) * k, y: to.y - (from.y - view.y) * k },
    viewport, content,
  );
}

/** A viewport point in picture pixels. */
export function toContent(view: MaskView, sx: number, sy: number): [number, number] {
  return [(sx - view.x) / view.scale, (sy - view.y) / view.scale];
}

/** Zoom factor of one wheel event: smooth for a trackpad, a notch for a mouse, bigger for a pinch. */
export function wheelFactor(deltaY: number, deltaMode: number, ctrlKey: boolean): number {
  const px = deltaMode === 1 ? deltaY * 16 : deltaMode === 2 ? deltaY * 400 : deltaY;
  return clamp(Math.exp(-px * (ctrlKey ? 0.01 : 0.0018)), 0.5, 2);
}
