import { useCallback, useEffect, useMemo, useRef, useState } from "react";
import type { PointerEvent as ReactPointerEvent, KeyboardEvent as ReactKeyboardEvent, MouseEvent as ReactMouseEvent } from "react";
import { pinchOf, wheelFactor, type MaskView, type Pinch, type Size } from "@/lib/maskView";
import {
  dragView,
  isZoomed,
  keepView,
  pinchStage,
  restView,
  stepZoom,
  toggleZoom,
  zoomBy,
  zoomPercent,
  zoomToActual,
} from "@/lib/stageView";

interface StageViewInput {
  /** The element the picture is zoomed inside (the stage frame), once it is mounted. */
  el: HTMLElement | null;
  viewport: Size;
  /** The fitted picture box, which is what scale 1 shows. */
  box: Size;
  /** The picture's own pixel size when it is known. */
  natural: Size | null;
  /** A different value is a different picture: the view goes back to fit. */
  resetKey: string | null;
  /** Nothing to zoom (no still on the stage, or a render is running). */
  enabled: boolean;
}

/** What the controls and handlers of the zoomable stage frame need. */
export interface StageView {
  /** The picture's transform; `null` while it is fitted (the layout alone places it). */
  transform: string | null;
  zoomed: boolean;
  panning: boolean;
  /** 100 = the picture's own pixels one to one; null when its size is unknown. */
  percent: number | null;
  zoomIn: () => void;
  zoomOut: () => void;
  fit: () => void;
  /** Between fit and one to one. */
  toggleActual: () => void;
  handlers: {
    onPointerDown: (e: ReactPointerEvent<HTMLElement>) => void;
    onPointerMove: (e: ReactPointerEvent<HTMLElement>) => void;
    onPointerUp: (e: ReactPointerEvent<HTMLElement>) => void;
    onPointerCancel: (e: ReactPointerEvent<HTMLElement>) => void;
    onDoubleClick: (e: ReactMouseEvent<HTMLElement>) => void;
  };
  /** Stage keyboard: + and - zoom, 0 fits, 1 shows one to one. Returns whether the key was used. */
  onKey: (e: ReactKeyboardEvent<HTMLElement>) => boolean;
}

/**
 * Zoom and pan of the still on the Stage: the wheel (and a trackpad pinch) zooms around the cursor, a drag pans
 * a zoomed picture, two fingers pinch, a double click toggles, and the buttons and keys step. The geometry is
 * `lib/stageView.ts`; this hook only holds the view and listens.
 */
export function useStageView({ el, viewport, box, natural, resetKey, enabled }: StageViewInput): StageView {
  const [view, setView] = useState<MaskView>({ scale: 1, x: 0, y: 0 });
  const [panning, setPanning] = useState(false);
  const live = useRef({ view, viewport, box, natural, enabled });
  live.current = { view, viewport, box, natural, enabled };

  const vw = viewport.width;
  const vh = viewport.height;
  const bw = box.width;
  const bh = box.height;
  const size = useMemo<{ viewport: Size; box: Size }>(
    () => ({ viewport: { width: vw, height: vh }, box: { width: bw, height: bh } }),
    [vw, vh, bw, bh]
  );

  // A different picture, or nothing to zoom: back to fit.
  useEffect(() => {
    setView(restView(live.current.viewport, live.current.box));
  }, [resetKey, enabled]);

  // The frame or the picture changed size: a zoomed picture stays where it can be seen, a fitted one re-centres.
  useEffect(() => {
    setView((current) => keepView(current, size.viewport, size.box));
  }, [size]);

  const pointers = useRef(new Map<number, { clientX: number; clientY: number }>());
  const pinch = useRef<Pinch | null>(null);
  const drag = useRef<{ id: number; x: number; y: number } | null>(null);

  // The wheel needs a listener that may cancel the page's own zoom, which React's cannot.
  useEffect(() => {
    if (!el) return;
    const onWheel = (e: WheelEvent) => {
      const now = live.current;
      if (!now.enabled) return;
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      const factor = wheelFactor(e.deltaY, e.deltaMode, e.ctrlKey);
      setView(zoomBy(now.view, factor, { x: e.clientX - rect.left, y: e.clientY - rect.top }, now.viewport, now.box));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [el]);

  const pointOf = useCallback(
    (e: { clientX: number; clientY: number }) => {
      const rect = el?.getBoundingClientRect();
      return { x: e.clientX - (rect?.left ?? 0), y: e.clientY - (rect?.top ?? 0) };
    },
    [el]
  );

  const onPointerDown = useCallback(
    (e: ReactPointerEvent<HTMLElement>) => {
      const now = live.current;
      if (!now.enabled) return;
      if (e.pointerType === "mouse" && e.button !== 0) return;
      // the zoom buttons are not part of the picture
      if ((e.target as HTMLElement).closest("[data-stage-ui]")) return;
      pointers.current.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });
      if (pointers.current.size === 2) {
        const [a, b] = [...pointers.current.values()];
        pinch.current = pinchOf(pointOf(a), pointOf(b));
        drag.current = null;
        e.currentTarget.setPointerCapture(e.pointerId);
      } else if (isZoomed(now.view)) {
        drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
        setPanning(true);
        e.currentTarget.setPointerCapture(e.pointerId);
      }
    },
    [pointOf]
  );

  const onPointerMove = useCallback(
    (e: ReactPointerEvent<HTMLElement>) => {
      if (!pointers.current.has(e.pointerId)) return;
      pointers.current.set(e.pointerId, { clientX: e.clientX, clientY: e.clientY });
      const now = live.current;
      if (pinch.current && pointers.current.size >= 2) {
        const [a, b] = [...pointers.current.values()];
        const to = pinchOf(pointOf(a), pointOf(b));
        setView(pinchStage(now.view, pinch.current, to, now.viewport, now.box));
        pinch.current = to;
      } else if (drag.current && drag.current.id === e.pointerId) {
        const dx = e.clientX - drag.current.x;
        const dy = e.clientY - drag.current.y;
        drag.current = { id: e.pointerId, x: e.clientX, y: e.clientY };
        setView(dragView(now.view, dx, dy, now.viewport, now.box));
      }
    },
    [pointOf]
  );

  const release = useCallback((e: ReactPointerEvent<HTMLElement>) => {
    pointers.current.delete(e.pointerId);
    if (pointers.current.size < 2) pinch.current = null;
    if (drag.current && drag.current.id === e.pointerId) drag.current = null;
    // one finger left on a zoomed picture carries on as a drag
    if (drag.current === null && pointers.current.size === 1 && isZoomed(live.current.view)) {
      const [id, at] = [...pointers.current.entries()][0];
      drag.current = { id, x: at.clientX, y: at.clientY };
    }
    if (drag.current === null) setPanning(false);
  }, []);

  const onDoubleClick = useCallback(
    (e: ReactMouseEvent<HTMLElement>) => {
      const now = live.current;
      if (!now.enabled || (e.target as HTMLElement).closest("[data-stage-ui]")) return;
      setView(toggleZoom(now.view, pointOf(e), now.viewport, now.box, now.natural));
    },
    [pointOf]
  );

  const zoomIn = useCallback(() => {
    const now = live.current;
    if (now.enabled) setView(stepZoom(now.view, 1, now.viewport, now.box));
  }, []);
  const zoomOut = useCallback(() => {
    const now = live.current;
    if (now.enabled) setView(stepZoom(now.view, -1, now.viewport, now.box));
  }, []);
  const fit = useCallback(() => setView(restView(live.current.viewport, live.current.box)), []);
  const toggleActual = useCallback(() => {
    const now = live.current;
    if (!now.enabled) return;
    const percent = zoomPercent(now.view, now.box, now.natural);
    setView(
      percent === 100 || (percent === null && isZoomed(now.view))
        ? restView(now.viewport, now.box)
        : zoomToActual(now.view, now.viewport, now.box, now.natural)
    );
  }, []);

  const onKey = useCallback(
    (e: ReactKeyboardEvent<HTMLElement>): boolean => {
      if (!live.current.enabled || e.ctrlKey || e.metaKey || e.altKey) return false;
      if (e.target !== e.currentTarget) return false;
      if (e.key === "+" || e.key === "=") zoomIn();
      else if (e.key === "-" || e.key === "_") zoomOut();
      else if (e.key === "0") fit();
      else if (e.key === "1") toggleActual();
      else return false;
      e.preventDefault();
      return true;
    },
    [zoomIn, zoomOut, fit, toggleActual]
  );

  const zoomed = enabled && isZoomed(view);
  return {
    transform: zoomed ? `translate(${view.x}px, ${view.y}px) scale(${view.scale})` : null,
    zoomed,
    panning,
    percent: enabled ? zoomPercent(zoomed ? view : { scale: 1, x: 0, y: 0 }, box, natural) : null,
    zoomIn,
    zoomOut,
    fit,
    toggleActual,
    handlers: { onPointerDown, onPointerMove, onPointerUp: release, onPointerCancel: release, onDoubleClick },
    onKey,
  };
}
