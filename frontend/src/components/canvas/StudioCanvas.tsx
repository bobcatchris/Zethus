import {
  useCallback,
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type ReactNode,
} from "react";
import { Maximize, ZoomIn, ZoomOut } from "lucide-react";
import { cn } from "@/lib/utils";

export type CanvasAspect = "16:9" | "9:16" | "1:1" | number;

interface StudioCanvasProps {
  /** Content aspect ratio used for letterbox centering (default "16:9"). */
  aspect?: CanvasAspect;
  className?: string;
  stageClassName?: string;
  zoomEnabled?: boolean;
  minZoom?: number;
  maxZoom?: number;
  /** Corner chips rendered top-left inside the matte (resolution, fps, …). */
  badges?: ReactNode;
  /** Non-interactive layer above the stage (re-enable pointer events inside). */
  overlay?: ReactNode;
  children?: ReactNode;
}

function resolveAspect(aspect: CanvasAspect): number {
  if (typeof aspect === "number") return aspect > 0 ? aspect : 16 / 9;
  switch (aspect) {
    case "9:16":
      return 9 / 16;
    case "1:1":
      return 1;
    case "16:9":
    default:
      return 16 / 9;
  }
}

function clamp(v: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, v));
}

/**
 * Main studio viewport.
 *
 * The surface is painted with the colorist-calibrated neutral matte
 * (--canvas-matte) so ambient UI chrome can never wash out video contrast in
 * either theme. Content is letterbox-centered for any aspect (16:9 / 9:16 /
 * 1:1 / arbitrary ratio) with wheel zoom-to-cursor, drag pan, and a reset.
 * Gestures mutate the DOM directly — zoom/pan never trigger React re-renders.
 */
export function StudioCanvas({
  aspect = "16:9",
  className,
  stageClassName,
  zoomEnabled = true,
  minZoom = 1,
  maxZoom = 8,
  badges,
  overlay,
  children,
}: StudioCanvasProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const readoutRef = useRef<HTMLSpanElement>(null);
  const viewRef = useRef({ zoom: 1, panX: 0, panY: 0 });
  const stageDimsRef = useRef({ w: 0, h: 0 });
  const dragRef = useRef<{ active: boolean; x: number; y: number }>({
    active: false,
    x: 0,
    y: 0,
  });
  const [size, setSize] = useState({ w: 0, h: 0 });

  const aspectNum = resolveAspect(aspect);
  const stageH = size.w > 0 ? Math.min(size.h, size.w / aspectNum) : 0;
  const stageW = stageH * aspectNum;

  const applyView = useCallback(() => {
    const stage = stageRef.current;
    if (!stage) return;
    const v = viewRef.current;
    // At zoom 1 the clamps collapse to 0 and re-center the stage.
    const maxX = ((v.zoom - 1) * stageDimsRef.current.w) / 2;
    const maxY = ((v.zoom - 1) * stageDimsRef.current.h) / 2;
    v.panX = clamp(v.panX, -maxX, maxX);
    v.panY = clamp(v.panY, -maxY, maxY);
    stage.style.transform = `translate3d(${v.panX}px, ${v.panY}px, 0) scale(${v.zoom})`;
    stage.style.cursor =
      v.zoom > 1 ? (dragRef.current.active ? "grabbing" : "grab") : "default";
    if (readoutRef.current) {
      readoutRef.current.textContent = `${Math.round(v.zoom * 100)}%`;
    }
  }, []);

  const zoomAt = useCallback(
    (cx: number, cy: number, factor: number) => {
      const el = containerRef.current;
      if (!el) return;
      const v = viewRef.current;
      const next = clamp(v.zoom * factor, minZoom, maxZoom);
      if (next === v.zoom) return;
      const rect = el.getBoundingClientRect();
      // Keep the content point under the cursor anchored while zooming.
      const sx = (cx - rect.width / 2 - v.panX) / v.zoom;
      const sy = (cy - rect.height / 2 - v.panY) / v.zoom;
      v.panX = cx - rect.width / 2 - sx * next;
      v.panY = cy - rect.height / 2 - sy * next;
      v.zoom = next;
      applyView();
    },
    [applyView, minZoom, maxZoom]
  );

  const zoomCentered = useCallback(
    (factor: number) => {
      const el = containerRef.current;
      if (!el) return;
      const rect = el.getBoundingClientRect();
      zoomAt(rect.width / 2, rect.height / 2, factor);
    },
    [zoomAt]
  );

  const resetView = useCallback(() => {
    viewRef.current = { zoom: 1, panX: 0, panY: 0 };
    applyView();
  }, [applyView]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (rect) setSize({ w: rect.width, h: rect.height });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, []);

  useLayoutEffect(() => {
    stageDimsRef.current = { w: stageW, h: stageH };
    applyView();
  }, [stageW, stageH, applyView]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el || !zoomEnabled) return;
    const onWheel = (e: WheelEvent) => {
      e.preventDefault();
      const rect = el.getBoundingClientRect();
      zoomAt(e.clientX - rect.left, e.clientY - rect.top, Math.exp(-e.deltaY * 0.0016));
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [zoomEnabled, zoomAt]);

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!zoomEnabled || e.button !== 0 || viewRef.current.zoom <= 1) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    dragRef.current = { active: true, x: e.clientX, y: e.clientY };
    applyView();
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!dragRef.current.active) return;
    const v = viewRef.current;
    v.panX += e.clientX - dragRef.current.x;
    v.panY += e.clientY - dragRef.current.y;
    dragRef.current.x = e.clientX;
    dragRef.current.y = e.clientY;
    applyView();
  };

  const endDrag = () => {
    if (!dragRef.current.active) return;
    dragRef.current.active = false;
    applyView();
  };

  const iconBtn =
    "flex h-6 w-6 items-center justify-center rounded text-white/70 transition-colors hover:bg-white/10 hover:text-white";

  return (
    <div
      ref={containerRef}
      className={cn(
        "relative touch-none select-none overflow-hidden bg-[var(--canvas-matte)]",
        className
      )}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
      onDoubleClick={zoomEnabled ? resetView : undefined}
    >
      <div className="absolute inset-0 flex items-center justify-center">
        <div
          ref={stageRef}
          className={cn(
            "relative bg-[var(--canvas-matte)] shadow-[0_8px_40px_rgba(0,0,0,0.55)] ring-1 ring-[var(--canvas-border)] will-change-transform",
            stageClassName
          )}
          style={{
            width: stageW > 0 ? stageW : undefined,
            height: stageH > 0 ? stageH : undefined,
            visibility: stageW > 0 ? "visible" : "hidden",
          }}
        >
          {children}
        </div>
      </div>

      {overlay != null && (
        <div className="pointer-events-none absolute inset-0 z-[5]">{overlay}</div>
      )}

      {badges != null && (
        <div className="absolute left-3 top-3 z-10 flex items-center gap-1.5">
          {badges}
        </div>
      )}

      {zoomEnabled && (
        <div className="absolute bottom-3 right-3 z-10 flex items-center gap-0.5 rounded-md border border-white/10 bg-black/40 p-1 backdrop-blur-sm">
          <button
            type="button"
            className={iconBtn}
            title="Zoom in"
            onClick={() => zoomCentered(1.25)}
          >
            <ZoomIn className="h-3.5 w-3.5" />
          </button>
          <span
            ref={readoutRef}
            className="min-w-[3.25rem] text-center font-mono text-[10px] tabular-nums text-white/80"
          >
            100%
          </span>
          <button
            type="button"
            className={iconBtn}
            title="Zoom out"
            onClick={() => zoomCentered(0.8)}
          >
            <ZoomOut className="h-3.5 w-3.5" />
          </button>
          <div className="mx-0.5 h-4 w-px bg-white/15" />
          <button
            type="button"
            className={iconBtn}
            title="Reset view (double-click)"
            onClick={resetView}
          >
            <Maximize className="h-3.5 w-3.5" />
          </button>
        </div>
      )}
    </div>
  );
}
