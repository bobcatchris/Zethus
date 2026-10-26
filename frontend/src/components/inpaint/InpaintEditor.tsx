// Studio Inpaint Mask Editor.
//
// Opens over the active session item (a rendered still, or the current frame
// of a completed clip) and lets the director paint a spatial conditioning
// mask with a radius/hardness brush, an eraser mode, per-stroke undo/redo,
// mask invert, and clear. Strokes render as a semi-transparent cyan overlay;
// the mask canvas keeps the source frame's natural pixel size so it lines up
// 1:1 with the conditioning image. "Apply Inpaint" packages the mask as a
// PNG data URL and broadcasts the apply event so the shell dispatches
// POST /api/v1/generate with the mask as spatial conditioning.
import { useCallback, useEffect, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { PointerEvent as ReactPointerEvent } from "react";
import {
  Brush,
  Check,
  Contrast,
  Eraser,
  Feather,
  Redo2,
  Trash2,
  Undo2,
  X,
} from "lucide-react";
import type { StudioItem } from "@/store/useStudioStore";
import { useStudioStore } from "@/store/useStudioStore";
import { cn } from "@/lib/utils";

const RADIUS_MIN = 4;
const RADIUS_MAX = 128;
const RADIUS_DEFAULT = 20;
const HARDNESS_MIN = 0;
const HARDNESS_MAX = 100;
const HARDNESS_DEFAULT = 100;
const MAX_UNDO = 24;

/** Mask paint color — studio cyan; the canvas renders at reduced opacity. */
const MASK_COLOR = "#22d3ee";

/** Longest mask edge in px — masks at source resolution line up 1:1 with conditioning. */
const MASK_MAX_EDGE = 1536;

/** Stage-to-editor request channel: the Stage's Inpaint action opens this editor. */
export const INPAINT_REQUEST_EVENT = "zethus:inpaint";

/**
 * Request the mask editor for a session item.
 * `baseImageUrl` overrides the item's own url (e.g. a captured video frame);
 * pass null to force the empty state.
 */
export function requestInpaintEditor(
  itemId: string,
  baseImageUrl?: string | null
): void {
  window.dispatchEvent(
    new CustomEvent(INPAINT_REQUEST_EVENT, {
      detail: { itemId, baseImageUrl: baseImageUrl ?? null },
    })
  );
}

/** Editor-to-shell apply channel: carries the packaged mask to /api/v1/generate. */
export const INPAINT_APPLY_EVENT = "zethus:inpaint-apply";

export interface InpaintApplyDetail {
  itemId: string;
  /** PNG data URL of the binary/feathered alpha mask. */
  maskPng: string;
  /** Base frame the mask was painted over (data URL or gateway-reachable URL). */
  baseImageUrl: string | null;
}

interface EditorSession {
  itemId: string;
  baseImageUrl: string | null;
}

/**
 * Self-contained shell overlay: listens for editor requests, resolves the
 * target item from the session store, and renders the modal through a body
 * portal so it stays viewport-anchored above every layer.
 */
export function InpaintEditor() {
  const [session, setSession] = useState<EditorSession | null>(null);

  useEffect(() => {
    const onRequest = (e: Event) => {
      const detail = (e as CustomEvent<EditorSession>).detail;
      if (!detail) return;
      setSession({ itemId: detail.itemId, baseImageUrl: detail.baseImageUrl });
    };
    window.addEventListener(INPAINT_REQUEST_EVENT, onRequest);
    return () => window.removeEventListener(INPAINT_REQUEST_EVENT, onRequest);
  }, []);

  const item = useStudioStore((s) =>
    session ? (s.items.find((i) => i.id === session.itemId) ?? null) : null
  );

  if (!session || !item) return null;

  return (
    <MaskEditorPanel
      key={item.id}
      item={item}
      baseImageUrl={session.baseImageUrl ?? item.url ?? null}
      onClose={() => setSession(null)}
    />
  );
}

function MaskEditorPanel({
  item,
  baseImageUrl,
  onClose,
}: {
  item: StudioItem;
  /** Base frame to paint over (image url or captured video frame). */
  baseImageUrl: string | null;
  onClose: () => void;
}) {
  const baseRef = useRef<HTMLImageElement | null>(null);
  const maskCanvasRef = useRef<HTMLCanvasElement>(null);
  const stageRef = useRef<HTMLDivElement>(null);
  const paintingRef = useRef(false);
  const lastPointRef = useRef<{ x: number; y: number } | null>(null);
  const undoStackRef = useRef<ImageData[]>([]);
  const redoStackRef = useRef<ImageData[]>([]);

  // Brush radius is defined in display (stage) pixels — the ring cursor and
  // the painted stroke always agree on screen regardless of stage fit scale.
  const [radius, setRadius] = useState(RADIUS_DEFAULT);
  const [hardness, setHardness] = useState(HARDNESS_DEFAULT);
  const [eraser, setEraser] = useState(false);
  const [imageReady, setImageReady] = useState(false);
  const [undoCount, setUndoCount] = useState(0);
  const [redoCount, setRedoCount] = useState(0);
  const [exportError, setExportError] = useState(false);
  const [stageSize, setStageSize] = useState<{ w: number; h: number } | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);

  // Displayed brush diameter scales with the rendered stage vs mask pixels.
  const displayScale = stageSize && baseRef.current
    ? stageSize.w / baseRef.current.naturalWidth
    : 1;

  /** Coordinate of a pointer event in mask-canvas pixel space. */
  const toMaskPoint = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>): { x: number; y: number } | null => {
      const canvas = maskCanvasRef.current;
      const stage = stageRef.current;
      if (!canvas || !stage) return null;
      const rect = stage.getBoundingClientRect();
      return {
        x: ((event.clientX - rect.left) / rect.width) * canvas.width,
        y: ((event.clientY - rect.top) / rect.height) * canvas.height,
      };
    },
    []
  );

  /**
   * Stamp a hardness-feathered disc at a mask-space point: solid core out to
   * radius*hardness, linear falloff to the rim. Hardness 100 yields the
   * default binary brush.
   */
  const stampAt = useCallback(
    (ctx: CanvasRenderingContext2D, x: number, y: number, radiusMask: number) => {
      const inner = Math.max(0, radiusMask * (hardness / 100) - 0.01);
      const gradient = ctx.createRadialGradient(x, y, inner, x, y, Math.max(radiusMask, 0.5));
      gradient.addColorStop(0, MASK_COLOR);
      gradient.addColorStop(1, "rgba(34, 211, 238, 0)");
      ctx.fillStyle = gradient;
      ctx.beginPath();
      ctx.arc(x, y, Math.max(radiusMask, 0.5), 0, Math.PI * 2);
      ctx.fill();
    },
    [hardness]
  );

  /** Paint a segment as evenly spaced feathered stamps. */
  const drawSegment = useCallback(
    (from: { x: number; y: number }, to: { x: number; y: number }) => {
      const ctx = maskCanvasRef.current?.getContext("2d");
      if (!ctx) return;
      ctx.globalCompositeOperation = eraser ? "destination-out" : "source-over";
      const radiusMask = radius / displayScale;
      const dx = to.x - from.x;
      const dy = to.y - from.y;
      const dist = Math.hypot(dx, dy);
      const step = Math.max(1, radiusMask * 0.3);
      const steps = Math.max(1, Math.ceil(dist / step));
      for (let i = 0; i <= steps; i++) {
        stampAt(ctx, from.x + (dx * i) / steps, from.y + (dy * i) / steps, radiusMask);
      }
    },
    [radius, displayScale, eraser, stampAt]
  );

  /** Snapshot of the current mask, for the undo/redo stacks. */
  const snapshot = useCallback((): ImageData | null => {
    const canvas = maskCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return null;
    return ctx.getImageData(0, 0, canvas.width, canvas.height);
  }, []);

  const pushUndo = useCallback(() => {
    const snap = snapshot();
    if (!snap) return;
    undoStackRef.current.push(snap);
    if (undoStackRef.current.length > MAX_UNDO) undoStackRef.current.shift();
    redoStackRef.current = [];
    setUndoCount(undoStackRef.current.length);
    setRedoCount(0);
  }, [snapshot]);

  // Load the base frame. The mask canvas is sized in a separate effect once
  // it is actually mounted (it only renders after imageReady flips true).
  useEffect(() => {
    if (!baseImageUrl) {
      setImageReady(false);
      return;
    }
    setExportError(false);
    undoStackRef.current = [];
    redoStackRef.current = [];
    setUndoCount(0);
    setRedoCount(0);
    const img = new Image();
    img.crossOrigin = "anonymous";
    img.onload = () => {
      baseRef.current = img;
      setImageReady(true);
    };
    img.onerror = () => setImageReady(false);
    img.src = baseImageUrl;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [baseImageUrl]);

  // Size the mask canvas to the frame's natural pixels (capped) once both
  // the frame and the canvas element exist.
  useEffect(() => {
    if (!imageReady) return;
    const img = baseRef.current;
    const canvas = maskCanvasRef.current;
    if (!img || !canvas) return;
    const scale = Math.min(1, MASK_MAX_EDGE / Math.max(img.naturalWidth, img.naturalHeight));
    canvas.width = Math.round(img.naturalWidth * scale);
    canvas.height = Math.round(img.naturalHeight * scale);
    canvas.getContext("2d")?.clearRect(0, 0, canvas.width, canvas.height);
  }, [imageReady]);

  // Fit the stage to the editor viewport once both the frame and the panel
  // are measurable; re-fit on window resizes.
  useEffect(() => {
    if (!imageReady) return;
    const viewport = stageRef.current?.parentElement;
    const img = baseRef.current;
    if (!viewport || !img) return;
    const fit = () => {
      const pad = 32;
      const maxW = viewport.clientWidth - pad;
      const maxH = viewport.clientHeight - pad;
      const scale = Math.min(maxW / img.naturalWidth, maxH / img.naturalHeight, 1);
      setStageSize({
        w: Math.max(80, Math.round(img.naturalWidth * scale)),
        h: Math.max(60, Math.round(img.naturalHeight * scale)),
      });
    };
    fit();
    window.addEventListener("resize", fit);
    return () => window.removeEventListener("resize", fit);
  }, [imageReady]);

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.button !== 0) return;
    const point = toMaskPoint(event);
    if (!point) return;
    // Synthetic pointers (a11y tools, automation) cannot be captured — the
    // spec makes setPointerCapture throw for them; the stroke must survive.
    try {
      event.currentTarget.setPointerCapture(event.pointerId);
    } catch {
      /* uncapturable pointer — paint anyway */
    }
    pushUndo();
    paintingRef.current = true;
    lastPointRef.current = point;
    drawSegment(point, point);
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const stage = stageRef.current;
    if (stage) {
      const rect = stage.getBoundingClientRect();
      setCursor({ x: event.clientX - rect.left, y: event.clientY - rect.top });
    }
    if (!paintingRef.current) return;
    const point = toMaskPoint(event);
    const last = lastPointRef.current;
    if (!point || !last) return;
    drawSegment(last, point);
    lastPointRef.current = point;
  };

  const endStroke = () => {
    paintingRef.current = false;
    lastPointRef.current = null;
  };

  const handleUndo = () => {
    const ctx = maskCanvasRef.current?.getContext("2d");
    const snap = undoStackRef.current.pop();
    const current = snapshot();
    if (!ctx || !snap || !current) return;
    redoStackRef.current.push(current);
    ctx.putImageData(snap, 0, 0);
    setUndoCount(undoStackRef.current.length);
    setRedoCount(redoStackRef.current.length);
  };

  const handleRedo = () => {
    const ctx = maskCanvasRef.current?.getContext("2d");
    const snap = redoStackRef.current.pop();
    const current = snapshot();
    if (!ctx || !snap || !current) return;
    undoStackRef.current.push(current);
    ctx.putImageData(snap, 0, 0);
    setUndoCount(undoStackRef.current.length);
    setRedoCount(redoStackRef.current.length);
  };

  /** Invert the mask: solid cyan everywhere the mask is empty, holes where it was painted. */
  const handleInvert = () => {
    const canvas = maskCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    pushUndo();
    const inversion = document.createElement("canvas");
    inversion.width = canvas.width;
    inversion.height = canvas.height;
    const ictx = inversion.getContext("2d");
    if (!ictx) return;
    ictx.fillStyle = MASK_COLOR;
    ictx.fillRect(0, 0, canvas.width, canvas.height);
    ictx.globalCompositeOperation = "destination-out";
    ictx.drawImage(canvas, 0, 0);
    ctx.clearRect(0, 0, canvas.width, canvas.height);
    ctx.globalCompositeOperation = "source-over";
    ctx.drawImage(inversion, 0, 0);
  };

  const handleClear = () => {
    const canvas = maskCanvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    pushUndo();
    ctx.clearRect(0, 0, canvas.width, canvas.height);
  };

  /**
   * Apply Inpaint: package the mask as a PNG data URL and broadcast the
   * apply event so the shell dispatches POST /api/v1/generate with the mask
   * as spatial conditioning and appends the masked regeneration branch.
   */
  const handleApplyInpaint = () => {
    const canvas = maskCanvasRef.current;
    if (!canvas) return;
    try {
      const maskPng = canvas.toDataURL("image/png");
      window.dispatchEvent(
        new CustomEvent<InpaintApplyDetail>(INPAINT_APPLY_EVENT, {
          detail: { itemId: item.id, maskPng, baseImageUrl },
        })
      );
      onClose();
    } catch {
      setExportError(true); // cross-origin base frame taints the mask export
    }
  };

  const toolButton =
    "flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full text-muted-foreground transition-colors hover:bg-white/10 hover:text-foreground disabled:cursor-not-allowed disabled:opacity-30";

  return createPortal(
    <div className="fixed inset-0 z-50 flex items-center justify-center p-6">
      {/* Scrim */}
      <div onClick={onClose} className="absolute inset-0 bg-black/50 backdrop-blur-[2px]" />

      {/* Panel */}
      <div className="relative flex h-[82vh] w-full max-w-4xl flex-col overflow-hidden rounded-3xl border border-white/10 bg-black/60 shadow-2xl backdrop-blur-2xl">
        {/* Header */}
        <div className="flex items-center justify-between px-4 py-2.5">
          <div className="flex min-w-0 items-center gap-2">
            <Brush className="size-3.5 shrink-0 text-primary" />
            <span className="text-xs font-semibold text-foreground">Inpaint Mask</span>
            <span className="truncate font-mono text-[10px] text-muted-foreground">
              {item.prompt || item.id}
            </span>
            {/* Semantics hint: painted cyan = region the pipeline repaints */}
            <span className="ml-1 hidden shrink-0 font-mono text-[9px] uppercase tracking-wider text-muted-foreground/60 sm:inline">
              Cyan marks the repaint region
            </span>
          </div>
          <button
            type="button"
            onClick={onClose}
            title="Close mask editor"
            className="cursor-pointer rounded-full p-1.5 text-muted-foreground transition-colors hover:bg-white/10 hover:text-foreground"
          >
            <X className="size-4" />
          </button>
        </div>

        {/* Stage: base frame + cyan overlay mask + floating toolbar */}
        <div className="relative flex min-h-0 flex-1 items-center justify-center overflow-hidden bg-[var(--canvas-matte)] p-4">
          {!baseImageUrl || !imageReady ? (
            <div className="flex flex-col items-center gap-2 text-center">
              <Brush className="size-6 text-muted-foreground/40" />
              <p className="max-w-xs text-xs text-muted-foreground">
                {baseImageUrl
                  ? "Loading frame..."
                  : "This item has no rendered frame to mask yet."}
              </p>
            </div>
          ) : (
            <div
              ref={stageRef}
              onPointerDown={handlePointerDown}
              onPointerMove={handlePointerMove}
              onPointerUp={endStroke}
              onPointerCancel={endStroke}
              onPointerLeave={() => setCursor(null)}
              className="relative touch-none cursor-none select-none"
              style={{ width: stageSize?.w, height: stageSize?.h }}
            >
              <img
                src={baseImageUrl}
                alt={item.prompt || item.id}
                draggable={false}
                className="pointer-events-none absolute inset-0 h-full w-full object-fill"
              />
              {/* Semi-transparent cyan mask overlay — stroke data stays full alpha */}
              <canvas
                ref={maskCanvasRef}
                className="pointer-events-none absolute inset-0 h-full w-full opacity-55"
              />

              {/* Ring cursor at the exact brush diameter; difference blend keeps
                  it visible over any frame content. Dashed ring = eraser mode. */}
              {cursor && (
                <span
                  aria-hidden="true"
                  className={cn(
                    "pointer-events-none absolute rounded-full border-[1.5px] border-white mix-blend-difference",
                    eraser && "border-dashed",
                  )}
                  style={{
                    left: cursor.x,
                    top: cursor.y,
                    width: radius * 2,
                    height: radius * 2,
                    transform: "translate(-50%, -50%)",
                  }}
                />
              )}
            </div>
          )}

          {/* Export error floats above the toolbar */}
          {exportError && (
            <p className="absolute bottom-[70px] left-1/2 -translate-x-1/2 rounded-full border border-telemetry-amber/40 bg-black/70 px-3 py-1 text-[10px] text-telemetry-amber backdrop-blur-md">
              Mask export blocked: the base frame is cross-origin. Re-import it as a local asset.
            </p>
          )}

          {/* Floating toolbar pill */}
          <div className="absolute bottom-4 left-1/2 flex -translate-x-1/2 items-center gap-1.5 rounded-full border border-white/10 bg-black/60 px-3 py-1.5 shadow-2xl backdrop-blur-2xl">
            <Brush className="size-3.5 shrink-0 text-muted-foreground" />
            <input
              type="range"
              min={RADIUS_MIN}
              max={RADIUS_MAX}
              step={1}
              value={radius}
              onChange={(e) => setRadius(parseInt(e.target.value, 10))}
              aria-label="Brush radius"
              title={`Brush radius: ${radius} px`}
              className="h-1 w-24 shrink-0 cursor-pointer rounded-full bg-white/15 accent-primary"
            />
            <span className="w-10 shrink-0 text-right font-mono text-[10px] font-semibold text-foreground">
              {radius} px
            </span>

            <Feather className="ml-1 size-3.5 shrink-0 text-muted-foreground" />
            <input
              type="range"
              min={HARDNESS_MIN}
              max={HARDNESS_MAX}
              step={5}
              value={hardness}
              onChange={(e) => setHardness(parseInt(e.target.value, 10))}
              aria-label="Brush hardness"
              title={`Brush hardness: ${hardness}% (100% is a hard binary edge)`}
              className="h-1 w-20 shrink-0 cursor-pointer rounded-full bg-white/15 accent-primary"
            />
            <span className="w-8 shrink-0 text-right font-mono text-[10px] font-semibold text-foreground">
              {hardness}%
            </span>

            <span aria-hidden="true" className="mx-0.5 h-4 w-px shrink-0 bg-white/10" />

            <button
              type="button"
              onClick={() => setEraser((v) => !v)}
              aria-pressed={eraser}
              title={eraser ? "Switch to brush" : "Switch to eraser"}
              className={cn(
                "flex size-8 shrink-0 cursor-pointer items-center justify-center rounded-full transition-colors",
                eraser
                  ? "bg-primary/20 text-primary"
                  : "text-muted-foreground hover:bg-white/10 hover:text-foreground",
              )}
            >
              <Eraser className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={handleUndo}
              disabled={undoCount === 0}
              title="Undo last stroke"
              className={toolButton}
            >
              <Undo2 className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={handleRedo}
              disabled={redoCount === 0}
              title="Redo stroke"
              className={toolButton}
            >
              <Redo2 className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={handleInvert}
              title="Invert the mask"
              className={toolButton}
            >
              <Contrast className="size-3.5" />
            </button>
            <button
              type="button"
              onClick={handleClear}
              disabled={undoCount === 0}
              title="Clear the mask"
              className={toolButton}
            >
              <Trash2 className="size-3.5" />
            </button>

            <span aria-hidden="true" className="mx-0.5 h-4 w-px shrink-0 bg-white/10" />

            <button
              type="button"
              onClick={onClose}
              className="h-8 shrink-0 cursor-pointer rounded-full border border-white/10 px-3 text-[10px] font-semibold tracking-wide text-muted-foreground transition-colors hover:text-foreground"
            >
              Cancel
            </button>
            <button
              type="button"
              onClick={handleApplyInpaint}
              disabled={!imageReady}
              title="Attach the mask and dispatch masked generation"
              className={cn(
                "flex h-8 shrink-0 items-center gap-1.5 rounded-full bg-primary px-3.5 text-[10px] font-bold tracking-wide text-primary-foreground shadow-neon-cyan transition-all",
                imageReady
                  ? "cursor-pointer hover:brightness-110 hover:shadow-[0_0_24px_-4px_rgba(6,182,212,0.6)] active:scale-[0.98]"
                  : "cursor-not-allowed opacity-40",
              )}
            >
              <Check className="size-3.5" />
              Apply Inpaint
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
