import { useCallback, useMemo, useRef, useState, type RefObject } from "react";

/**
 * Spatial Canvas viewport transform — pan/zoom gesture math.
 *
 * The transform maps world coordinates (node space) onto screen pixels:
 *
 *   screen = (world * zoom) + translate
 *
 * `x` / `y` are the screen-space translation and `zoom` is the uniform scale.
 * All gesture entry points are pure math on the committed transform; updates
 * are coalesced to one per animation frame so pointer-event storms can never
 * push the UI thread past the 16.6 ms budget (PRD section 5.2).
 */

export const MIN_ZOOM = 0.15;
export const MAX_ZOOM = 3.0;

export interface CanvasTransform {
  x: number;
  y: number;
  zoom: number;
}

export interface ViewportSize {
  width: number;
  height: number;
}

/** World-space bounding box of a set of nodes (padding included by caller). */
export interface CanvasBounds {
  minX: number;
  minY: number;
  maxX: number;
  maxY: number;
}

export const IDENTITY_TRANSFORM: CanvasTransform = { x: 0, y: 0, zoom: 1 };

export function clampZoom(zoom: number): number {
  return Math.min(MAX_ZOOM, Math.max(MIN_ZOOM, zoom));
}

/** Screen point -> world point for the given transform. */
export function screenToWorld(px: number, py: number, t: CanvasTransform): { x: number; y: number } {
  return { x: (px - t.x) / t.zoom, y: (py - t.y) / t.zoom };
}

/** World point -> screen point for the given transform. */
export function worldToScreen(wx: number, wy: number, t: CanvasTransform): { x: number; y: number } {
  return { x: wx * t.zoom + t.x, y: wy * t.zoom + t.y };
}

/**
 * Zoom while keeping the world point under `cursor` pinned to that same screen
 * position (the Figma/tldraw wheel behaviour). Pure: returns the next
 * transform without mutating anything.
 */
export function zoomAtPoint(
  cursorX: number,
  cursorY: number,
  nextZoom: number,
  t: CanvasTransform,
): CanvasTransform {
  const zoom = clampZoom(nextZoom);
  const scale = zoom / t.zoom;
  return {
    zoom,
    x: cursorX - (cursorX - t.x) * scale,
    y: cursorY - (cursorY - t.y) * scale,
  };
}

/**
 * "Fit to View": scale + center a world bounding box inside a viewport with
 * symmetric padding. Returns the identity transform when the box is empty or
 * degenerate so an empty canvas never divides by zero.
 */
export function fitToBounds(
  bounds: CanvasBounds,
  viewport: ViewportSize,
  padding = 80,
): CanvasTransform {
  const boxWidth = bounds.maxX - bounds.minX;
  const boxHeight = bounds.maxY - bounds.minY;
  if (boxWidth <= 0 || boxHeight <= 0 || viewport.width <= 0 || viewport.height <= 0) {
    return { ...IDENTITY_TRANSFORM };
  }
  const availWidth = Math.max(1, viewport.width - padding * 2);
  const availHeight = Math.max(1, viewport.height - padding * 2);
  const zoom = clampZoom(Math.min(availWidth / boxWidth, availHeight / boxHeight));
  return {
    zoom,
    x: (viewport.width - boxWidth * zoom) / 2 - bounds.minX * zoom,
    y: (viewport.height - boxHeight * zoom) / 2 - bounds.minY * zoom,
  };
}

/** CSS transform string for a world layer. */
export function transformToCss(t: CanvasTransform): string {
  return `translate(${t.x}px, ${t.y}px) scale(${t.zoom})`;
}

/** Axis-aligned world bounding box of rectangular items (nodes). */
export function boundsOfNodes(nodes: ReadonlyArray<{ x: number; y: number; width: number; height: number }>): CanvasBounds {
  if (nodes.length === 0) return { minX: 0, minY: 0, maxX: 0, maxY: 0 };
  let minX = Infinity;
  let minY = Infinity;
  let maxX = -Infinity;
  let maxY = -Infinity;
  for (const n of nodes) {
    minX = Math.min(minX, n.x);
    minY = Math.min(minY, n.y);
    maxX = Math.max(maxX, n.x + n.width);
    maxY = Math.max(maxY, n.y + n.height);
  }
  return { minX, minY, maxX, maxY };
}

interface UseCanvasTransformOptions {
  initial?: CanvasTransform;
  /** Called with the final transform whenever a gesture settles. */
  onCommit?: (t: CanvasTransform) => void;
}

export interface CanvasTransformApi {
  transform: CanvasTransform;
  /** Live ref for pointer handlers that must read between renders. */
  transformRef: RefObject<CanvasTransform>;
  cssTransform: string;
  /** Pan by a screen-space delta (pixels). */
  panBy: (dx: number, dy: number) => void;
  /** Zoom by a multiplicative factor pinned to a screen-space cursor. */
  zoomByFactor: (cursorX: number, cursorY: number, factor: number) => void;
  /** Zoom to an absolute scale pinned to a screen-space cursor. */
  zoomTo: (cursorX: number, cursorY: number, zoom: number) => void;
  /** Jump to an explicit transform (fit-to-view results land here). */
  setTransform: (t: CanvasTransform) => void;
  /** Reset to the identity transform. */
  reset: () => void;
}

export function useCanvasTransform(
  options: UseCanvasTransformOptions = {},
): CanvasTransformApi {
  const { initial = IDENTITY_TRANSFORM, onCommit } = options;

  const [transform, setTransformState] = useState<CanvasTransform>(initial);
  const transformRef = useRef<CanvasTransform>(initial);
  const frameRef = useRef<number | null>(null);
  const pendingRef = useRef<CanvasTransform | null>(null);
  const onCommitRef = useRef(onCommit);
  onCommitRef.current = onCommit;

  /** Coalesce writes: pointer handlers can fire faster than frames render. */
  const commit = useCallback((next: CanvasTransform) => {
    transformRef.current = next;
    pendingRef.current = next;
    if (frameRef.current !== null) return;
    frameRef.current = requestAnimationFrame(() => {
      frameRef.current = null;
      const pending = pendingRef.current;
      pendingRef.current = null;
      if (pending) setTransformState(pending);
    });
  }, []);

  const panBy = useCallback(
    (dx: number, dy: number) => {
      const t = transformRef.current;
      commit({ ...t, x: t.x + dx, y: t.y + dy });
    },
    [commit],
  );

  const zoomTo = useCallback(
    (cursorX: number, cursorY: number, zoom: number) => {
      commit(zoomAtPoint(cursorX, cursorY, zoom, transformRef.current));
    },
    [commit],
  );

  const zoomByFactor = useCallback(
    (cursorX: number, cursorY: number, factor: number) => {
      const t = transformRef.current;
      commit(zoomAtPoint(cursorX, cursorY, t.zoom * factor, t));
    },
    [commit],
  );

  const setTransform = useCallback(
    (next: CanvasTransform) => {
      commit(next);
      onCommitRef.current?.(next);
    },
    [commit],
  );

  const reset = useCallback(() => {
    setTransform({ ...IDENTITY_TRANSFORM });
  }, [setTransform]);

  const cssTransform = useMemo(() => transformToCss(transform), [transform]);

  return {
    transform,
    transformRef,
    cssTransform,
    panBy,
    zoomByFactor,
    zoomTo,
    setTransform,
    reset,
  };
}
