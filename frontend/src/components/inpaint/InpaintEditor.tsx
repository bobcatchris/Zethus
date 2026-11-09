// Studio inpaint mask editor.
//
// Opens over the active session item (a rendered still, or the current frame of a clip) and lets the
// director paint the area to change. The mask is a list of vector operations in picture pixels
// (lib/maskOps.ts): brush and eraser strokes with a size and a hardness, invert, clear. The screen draws
// it as SVG over the picture as a translucent rubylith red (MaskLayer), so the painted area reads as a
// marking pen rather than a filter; a second view blends it as a difference, for pictures that are red
// themselves. Either way it stays crisp at any zoom; undo is dropping the last operation. The wheel
// zooms around the cursor, Space / H / the middle button move the picture, and the brush keeps its size
// on screen, so zooming in is how a stroke gets finer. On a touchscreen one finger paints, two fingers
// pinch and move the picture, and a second finger landing drops the stroke the first one had begun (it
// was a gesture).
//
// "Apply" rasterises the same operations into an opaque grey PNG (white = repaint, black = keep, soft
// where the brush was soft; lib/maskRaster.ts) and broadcasts INPAINT_APPLY_EVENT with the picture, what
// the painted area should show and the checkpoint that redraws it, so the shell dispatches
// POST /api/v1/generate as a repaint: sized to the picture, drawn only inside the mask. Only a checkpoint
// whose catalogue entry says it can repaint is used; when none is selected the footer says so and offers one.
import { useCallback, useEffect, useMemo, useReducer, useRef, useState } from "react";
import { createPortal } from "react-dom";
import type { PointerEvent as ReactPointerEvent, ReactNode } from "react";
import { Blend, Brush, Check, Contrast, Eraser, Hand, Maximize, Minus, Plus, Redo2, Trash2, Undo2, X } from "lucide-react";
import type { StudioItem } from "@/store/useStudioStore";
import { useStudioStore } from "@/store/useStudioStore";
import { chooseInpaintModel, useModelStore } from "@/store/useModelStore";
import { routeIsCore, workerRunNote } from "@/lib/routeLimits";
import { USE_MOCK_TELEMETRY } from "@/lib/gateway";
import { cn } from "@/lib/utils";
import {
  commitOp,
  EMPTY_HISTORY,
  mayHavePaint,
  pushPoint,
  rasterIsEmpty,
  redoOp,
  undoOp,
  type MaskHistory,
  type MaskOp,
  type StrokeOp,
} from "@/lib/maskOps";
import {
  clampView,
  fitScale,
  fitView,
  panBy,
  pinchOf,
  pinchView,
  toContent,
  wheelFactor,
  zoomAt,
  zoomLimits,
  zoomTo,
  type MaskView,
  type Pinch,
  type Size,
} from "@/lib/maskView";
import { rasterizeMask } from "@/lib/maskRaster";
import { useCoarsePointer } from "@/lib/useCoarsePointer";
import { MaskLayer, type MaskDisplay } from "./MaskLayer";

/** Brush diameter on screen, in px. */
const SIZE_MIN = 8;
const SIZE_MAX = 320;
const SIZE_DEFAULT = 48;
const SIZE_STEP = 8;
const HARDNESS_DEFAULT = 100;

/** Longest edge of the exported mask in px. The engine resizes it to the render, so a larger one buys nothing. */
const MASK_MAX_EDGE = 1536;

/** A pointer move shorter than this many screen px adds no point to a stroke. */
const MIN_POINT_GAP = 0.6;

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

/** Editor-to-shell apply channel: carries the packaged repaint to /api/v1/generate. */
export const INPAINT_APPLY_EVENT = "zethus:inpaint-apply";

export interface InpaintApplyDetail {
  itemId: string;
  /** PNG data URL of the mask: opaque grey, white = repaint, black = keep, soft where the brush was soft. */
  maskPng: string;
  /** Base frame the mask was painted over (data URL, gateway-reachable URL, or the blob: URL of an import). */
  baseImageUrl: string | null;
  /** What the painted area should show; empty = redo it from the shot's own prompt. */
  prompt: string;
  /** The checkpoint that redraws it (one whose catalogue entry says it can); null only on the dev simulator. */
  modelId: string | null;
  /** Pixel size of the base frame: a repaint comes back at exactly this size. */
  width: number;
  height: number;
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

  // The editor belongs to one shot of the session on the stage. When that shot leaves it ("+ New", opening
  // another session, removing the shot) the editor goes with it, mask and undo history included, and does
  // not come back when the session does.
  useEffect(() => {
    if (session && !item) setSession(null);
  }, [session, item]);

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

type Tool = "brush" | "eraser" | "pan";

type Drag =
  | { kind: "pan"; x: number; y: number }
  | { kind: "stroke" };

type HistoryAction = { type: "commit"; op: MaskOp } | { type: "undo" } | { type: "redo" };

function historyReducer(history: MaskHistory, action: HistoryAction): MaskHistory {
  if (action.type === "commit") return commitOp(history, action.op);
  return action.type === "undo" ? undoOp(history) : redoOp(history);
}

/** Typing in a field leaves the shortcuts alone; a slider is not typing. */
function isTyping(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  if (target.isContentEditable) return true;
  if (target instanceof HTMLTextAreaElement || target instanceof HTMLSelectElement) return true;
  return target instanceof HTMLInputElement && target.type !== "range";
}

/** Synthetic pointers (accessibility tools, automation) cannot be captured; the stroke must survive. */
function capture(event: ReactPointerEvent<HTMLElement>): void {
  try {
    event.currentTarget.setPointerCapture(event.pointerId);
  } catch {
    /* uncapturable pointer: paint anyway */
  }
}

function release(event: ReactPointerEvent<HTMLElement>): void {
  try {
    if (event.currentTarget.hasPointerCapture(event.pointerId)) {
      event.currentTarget.releasePointerCapture(event.pointerId);
    }
  } catch {
    /* nothing held */
  }
}

/** An icon button of the toolbar; `on` makes it a toggle (pressed or not), left out it is a plain action. */
function ToolButton({
  title, on, disabled = false, onClick, children,
}: {
  title: string;
  on?: boolean;
  disabled?: boolean;
  onClick: () => void;
  children: ReactNode;
}) {
  return (
    <button
      type="button"
      className={cn("icon-btn", on && "on")}
      title={title}
      aria-label={title}
      aria-pressed={on}
      disabled={disabled}
      onClick={onClick}
    >
      {children}
    </button>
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
  const viewportRef = useRef<HTMLDivElement>(null);
  const [history, dispatch] = useReducer(historyReducer, EMPTY_HISTORY);
  const [tool, setTool] = useState<Tool>("brush");
  const [space, setSpace] = useState(false);
  const [swapped, setSwapped] = useState(false);
  const [size, setSize] = useState(SIZE_DEFAULT);
  const [hardness, setHardness] = useState(HARDNESS_DEFAULT);
  const [display, setDisplay] = useState<MaskDisplay>("tint");
  const [picture, setPicture] = useState<Size | null>(null);
  const [loadFailed, setLoadFailed] = useState(false);
  const [box, setBox] = useState<Size | null>(null);
  const [view, setView] = useState<MaskView | null>(null);
  const [cursor, setCursor] = useState<{ x: number; y: number } | null>(null);
  const [grabbing, setGrabbing] = useState(false);
  const [notice, setNotice] = useState<string | null>(null);
  const [prompt, setPrompt] = useState("");

  // The checkpoint that redraws the area: the one picked here, else the one selected in the inspector when it
  // can, else the one that made this shot. Picking here leaves the inspector's selection alone (an active
  // still keeps it on a video model for Animate). The dev simulator has no catalogue to ask.
  const models = useModelStore((s) => s.models);
  const selectedModelId = useModelStore((s) => s.selectedModelId);
  const [pickedModelId, setPickedModelId] = useState<string | null>(null);
  const choice = useMemo(
    () =>
      USE_MOCK_TELEMETRY ? null : chooseInpaintModel(models, [pickedModelId, selectedModelId, item.modelId]),
    [models, pickedModelId, selectedModelId, item.modelId]
  );
  const blocker = choice?.blocker ?? null;
  const alternative = choice?.alternative ?? null;

  // the stroke being drawn grows in place; `liveVersion` is what redraws it
  const liveRef = useRef<StrokeOp | null>(null);
  const [liveVersion, bump] = useReducer((n: number) => n + 1, 0);
  const dragRef = useRef<Drag | null>(null);
  // fingers on the picture (pointer id -> client position) and the two-finger gesture they make
  const touchesRef = useRef(new Map<number, { x: number; y: number }>());
  const pinchRef = useRef<Pinch | null>(null);
  const coarse = useCoarsePointer();
  // while the picture is fitted a resize re-fits it; once the user zooms or moves it, it stays where it is
  const fittedRef = useRef(true);
  // the wheel and the pan read the latest view without waiting for a render
  const viewRef = useRef<MaskView | null>(null);
  viewRef.current = view;

  const limits = useMemo(
    () => (picture && box ? zoomLimits(fitScale(box, picture)) : null),
    [picture, box]
  );

  const panning = tool === "pan" || space;

  // Leave the composer's text field: its focus would swallow the shortcuts.
  useEffect(() => {
    (document.activeElement as HTMLElement | null)?.blur?.();
  }, []);

  // Load the base frame for its size; the <img> in the viewport shows it.
  useEffect(() => {
    setPicture(null);
    setLoadFailed(false);
    if (!baseImageUrl) return;
    const img = new Image();
    img.onload = () => setPicture({ width: img.naturalWidth, height: img.naturalHeight });
    img.onerror = () => setLoadFailed(true);
    img.src = baseImageUrl;
    return () => {
      img.onload = null;
      img.onerror = null;
    };
  }, [baseImageUrl]);

  // Track the viewport's size.
  useEffect(() => {
    const el = viewportRef.current;
    if (!el) return;
    const read = () => setBox({ width: el.clientWidth, height: el.clientHeight });
    read();
    const observer = new ResizeObserver(read);
    observer.observe(el);
    return () => observer.disconnect();
  }, []);

  // Fit the picture once both are known, and again on a resize while it is still fitted.
  useEffect(() => {
    if (!box || !picture) return;
    const fitted = fitView(box, picture);
    const current = viewRef.current;
    if (!current || fittedRef.current || current.scale < fitted.scale) {
      fittedRef.current = true;
      setView(fitted);
    } else {
      setView(clampView(current, box, picture));
    }
  }, [box, picture]);

  // A new operation clears the "nothing is painted" message.
  useEffect(() => setNotice(null), [history.ops]);

  /** A viewport point (client coordinates) in picture pixels, held inside the picture. */
  const pictureAt = useCallback((clientX: number, clientY: number): [number, number] => {
    const rect = viewportRef.current?.getBoundingClientRect();
    const current = viewRef.current;
    if (!rect || !current || !picture) return [0, 0];
    const [x, y] = toContent(current, clientX - rect.left, clientY - rect.top);
    return [Math.min(picture.width, Math.max(0, x)), Math.min(picture.height, Math.max(0, y))];
  }, [picture]);

  /** The first two fingers on the picture as a pinch, in viewport px; null while there are fewer than two. */
  const readPinch = (): Pinch | null => {
    const rect = viewportRef.current?.getBoundingClientRect();
    const [a, b] = Array.from(touchesRef.current.values());
    if (!rect || !a || !b) return null;
    return pinchOf({ x: a.x - rect.left, y: a.y - rect.top }, { x: b.x - rect.left, y: b.y - rect.top });
  };

  const handlePointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (!view || !picture) return;
    if (event.pointerType === "touch") {
      touchesRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
      if (touchesRef.current.size >= 2) {
        // a second finger: what the first one had begun was a gesture, not a stroke
        event.preventDefault();
        capture(event);
        liveRef.current = null;
        dragRef.current = null;
        setGrabbing(false);
        setSwapped(false);
        setCursor(null);
        pinchRef.current = readPinch();
        bump();
        return;
      }
    }
    if (panning && event.button === 2) return; // nothing to paint or erase while the picture is being moved
    const wantsPan = event.button === 1 || (event.button === 0 && panning);
    if (wantsPan) {
      event.preventDefault();
      capture(event);
      dragRef.current = { kind: "pan", x: event.clientX, y: event.clientY };
      setGrabbing(true);
      return;
    }
    if (event.button !== 0 && event.button !== 2) return;
    event.preventDefault();
    capture(event);
    // the right button is the other tool: it erases with the brush and paints with the eraser
    const erase = event.button === 2 ? tool !== "eraser" : tool === "eraser";
    setSwapped(event.button === 2);
    liveRef.current = {
      kind: "stroke",
      erase,
      size: size / view.scale,
      hardness,
      points: [pictureAt(event.clientX, event.clientY)],
    };
    dragRef.current = { kind: "stroke" };
    bump();
  };

  const handlePointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === "touch" && touchesRef.current.has(event.pointerId)) {
      touchesRef.current.set(event.pointerId, { x: event.clientX, y: event.clientY });
      const from = pinchRef.current;
      if (from) {
        // two fingers: the picture follows them
        const to = readPinch();
        const held = viewRef.current;
        if (to && held && box && picture && limits) {
          const next = pinchView(held, from, to, limits, box, picture);
          pinchRef.current = to;
          fittedRef.current = false;
          viewRef.current = next;
          setView(next);
        }
        return;
      }
    }
    const rect = viewportRef.current?.getBoundingClientRect();
    if (rect) setCursor({ x: event.clientX - rect.left, y: event.clientY - rect.top });
    const drag = dragRef.current;
    const current = viewRef.current;
    if (!drag || !current) return;
    if (drag.kind === "pan") {
      if (!box || !picture) return;
      const next = panBy(current, event.clientX - drag.x, event.clientY - drag.y, box, picture);
      drag.x = event.clientX;
      drag.y = event.clientY;
      fittedRef.current = false;
      viewRef.current = next;
      setView(next);
      return;
    }
    const live = liveRef.current;
    if (!live) return;
    const gap = MIN_POINT_GAP / current.scale;
    const samples = event.nativeEvent.getCoalescedEvents?.() ?? [];
    for (const sample of samples.length > 0 ? samples : [event.nativeEvent]) {
      pushPoint(live.points, pictureAt(sample.clientX, sample.clientY), gap);
    }
    bump();
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    if (event.pointerType === "touch") {
      touchesRef.current.delete(event.pointerId);
      // with fingers still down the gesture goes on from where they are; with fewer than two it is over
      pinchRef.current = readPinch();
    }
    const drag = dragRef.current;
    if (!drag) return;
    dragRef.current = null;
    release(event);
    setGrabbing(false);
    setSwapped(false);
    const live = liveRef.current;
    liveRef.current = null;
    if (drag.kind === "stroke" && live) dispatch({ type: "commit", op: { ...live, points: live.points.slice() } });
    bump();
  };

  // The wheel zooms around the cursor. React's wheel listener is passive, so this one is native.
  useEffect(() => {
    const el = viewportRef.current;
    if (!el || !box || !picture || !limits) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const current = viewRef.current;
      if (!current) return;
      const rect = el.getBoundingClientRect();
      const next = zoomAt(
        current,
        wheelFactor(event.deltaY, event.deltaMode, event.ctrlKey),
        { x: event.clientX - rect.left, y: event.clientY - rect.top },
        limits, box, picture
      );
      fittedRef.current = false;
      viewRef.current = next;
      setView(next);
    };
    el.addEventListener("wheel", onWheel, { passive: false });
    return () => el.removeEventListener("wheel", onWheel);
  }, [box, picture, limits]);

  const zoomBy = (factor: number) => {
    if (!view || !box || !picture || !limits) return;
    fittedRef.current = false;
    setView(zoomAt(view, factor, { x: box.width / 2, y: box.height / 2 }, limits, box, picture));
  };

  const fit = () => {
    if (!box || !picture) return;
    fittedRef.current = true;
    setView(fitView(box, picture));
  };

  /** The zoom readout: fitted to 100 % and back. */
  const toggleActualSize = () => {
    if (!view || !box || !picture || !limits) return;
    if (Math.abs(view.scale - limits.min) < 0.005) {
      fittedRef.current = false;
      setView(zoomTo(view, 1, limits, box, picture));
    } else {
      fit();
    }
  };

  const undo = () => dispatch({ type: "undo" });
  const redo = () => dispatch({ type: "redo" });
  const invert = () => dispatch({ type: "commit", op: { kind: "invert" } });
  const clear = () => dispatch({ type: "commit", op: { kind: "clear" } });
  const swapDisplay = () => setDisplay((d) => (d === "tint" ? "difference" : "tint"));

  /**
   * Apply: rasterise the operations into the mask PNG and broadcast the apply event, so the shell
   * dispatches POST /api/v1/generate as a repaint of the painted area.
   */
  const apply = () => {
    if (!picture) return;
    if (blocker) {
      setNotice(blocker);
      return;
    }
    const canvas = rasterizeMask(history.ops, picture.width, picture.height, MASK_MAX_EDGE);
    const pixels = canvas?.getContext("2d")?.getImageData(0, 0, canvas.width, canvas.height).data;
    if (!canvas || !pixels) {
      setNotice("This browser could not build the mask.");
      return;
    }
    if (rasterIsEmpty(pixels)) {
      setNotice("Nothing is painted yet. Paint the area you want changed.");
      return;
    }
    window.dispatchEvent(
      new CustomEvent<InpaintApplyDetail>(INPAINT_APPLY_EVENT, {
        detail: {
          itemId: item.id,
          maskPng: canvas.toDataURL("image/png"),
          baseImageUrl,
          prompt: prompt.trim(),
          modelId: choice?.model?.model_id ?? null,
          width: picture.width,
          height: picture.height,
        },
      })
    );
    onClose();
  };

  // Shortcuts. The handlers change every render, so the listeners call through a ref.
  const actions = useRef({ undo, redo, invert, apply, fit, zoomBy, swapDisplay, onClose });
  actions.current = { undo, redo, invert, apply, fit, zoomBy, swapDisplay, onClose };
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (isTyping(event.target)) return;
      const act = actions.current;
      const mod = event.ctrlKey || event.metaKey;
      const key = event.key.toLowerCase();
      if (event.code === "Space") {
        event.preventDefault();
        if (!event.repeat) setSpace(true);
      } else if (mod && key === "z") {
        event.preventDefault();
        if (event.shiftKey) act.redo();
        else act.undo();
      } else if (mod && key === "y") {
        event.preventDefault();
        act.redo();
      } else if (mod && key === "enter") {
        event.preventDefault();
        act.apply();
      } else if (key === "escape") {
        act.onClose();
      } else if (!mod && !event.altKey) {
        if (key === "[") setSize((s) => Math.max(SIZE_MIN, s - SIZE_STEP));
        else if (key === "]") setSize((s) => Math.min(SIZE_MAX, s + SIZE_STEP));
        else if (key === "b") setTool("brush");
        else if (key === "e") setTool((t) => (t === "eraser" ? "brush" : "eraser"));
        else if (key === "h") setTool((t) => (t === "pan" ? "brush" : "pan"));
        else if (key === "i") act.invert();
        else if (key === "t") act.swapDisplay();
        else if (key === "0") act.fit();
        else if (key === "+" || key === "=") act.zoomBy(1.25);
        else if (key === "-") act.zoomBy(0.8);
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code !== "Space") return;
      // a focused button must not take the release of the pan key as a click
      if (!isTyping(event.target)) event.preventDefault();
      setSpace(false);
    };
    const onBlur = () => setSpace(false);
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    window.addEventListener("blur", onBlur);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
      window.removeEventListener("blur", onBlur);
    };
  }, []);

  const painted = mayHavePaint(history.ops);
  const live = liveRef.current;
  const showRing = cursor && !panning && picture && view;
  const brushActive = !panning && (swapped ? tool === "eraser" : tool === "brush");
  const eraserActive = !panning && (swapped ? tool === "brush" : tool === "eraser");

  return createPortal(
    <div className="mask-editor" role="dialog" aria-modal="true" aria-label="Inpaint mask">
      <div className="mask-scrim" onClick={onClose} />
      <div className="mask-panel">
        <div className="mask-head">
          <Brush size={16} aria-hidden="true" />
          <h2>Paint the area to change</h2>
          <span className="mask-sub">{item.prompt || item.id}</span>
          <button type="button" className="icon-btn sm" onClick={onClose} title="Close (Esc)" aria-label="Close mask editor">
            <X size={16} />
          </button>
        </div>

        {/* What the editor is for, in the three steps a first-time user needs; the shortcuts come after. */}
        <p className="mask-guide">
          Paint over the area you want to replace · Scroll wheel adjusts brush size · Describe changes below
        </p>

        <div
          ref={viewportRef}
          className="mask-viewport"
          style={{ cursor: panning ? (grabbing ? "grabbing" : "grab") : picture ? "none" : "default" }}
          onPointerDown={handlePointerDown}
          onPointerMove={handlePointerMove}
          onPointerUp={endDrag}
          onPointerCancel={endDrag}
          onPointerLeave={() => setCursor(null)}
          onContextMenu={(event) => event.preventDefault()}
        >
          {picture && view && baseImageUrl && (
            <div
              className="mask-content"
              style={{
                width: picture.width,
                height: picture.height,
                transform: `translate(${view.x}px, ${view.y}px) scale(${view.scale})`,
              }}
            >
              <img src={baseImageUrl} alt={item.prompt || item.id} draggable={false} />
              <MaskLayer
                ops={history.ops}
                live={live}
                liveVersion={liveVersion}
                width={picture.width}
                height={picture.height}
                display={display}
              />
            </div>
          )}

          {!picture && (
            <p className="mask-empty">
              {!baseImageUrl
                ? "This item has no rendered frame to mask yet."
                : loadFailed
                  ? "The frame could not be loaded."
                  : "Loading frame..."}
            </p>
          )}

          {showRing && (
            <span
              aria-hidden="true"
              className={cn("mask-ring", eraserActive && "erase")}
              style={{ left: cursor.x, top: cursor.y, width: size, height: size }}
            />
          )}

          {picture && view && (
            <div className="mask-zoom" role="group" aria-label="Zoom">
              <button type="button" className="icon-btn sm" onClick={() => zoomBy(0.8)} title="Zoom out (-)" aria-label="Zoom out">
                <Minus size={15} />
              </button>
              <button type="button" className="mask-zoom-readout" onClick={toggleActualSize} title="Fit / 100 % (0)">
                {Math.round(view.scale * 100)}%
              </button>
              <button type="button" className="icon-btn sm" onClick={() => zoomBy(1.25)} title="Zoom in (+)" aria-label="Zoom in">
                <Plus size={15} />
              </button>
              <button type="button" className="icon-btn sm" onClick={fit} title="Fit the picture (0)" aria-label="Fit the picture">
                <Maximize size={15} />
              </button>
            </div>
          )}

          {picture && history.ops.length === 0 && (
            <p className="mask-hint">
              {coarse
                ? "Two fingers zoom and move the picture"
                : "Wheel to zoom, hold Space to move, right-click erases"}
            </p>
          )}
          {notice && <p className="mask-notice" role="status">{notice}</p>}
        </div>

        <div className="mask-tools">
          <div className="mask-prompt">
            <input
              type="text"
              value={prompt}
              onChange={(event) => setPrompt(event.target.value)}
              onKeyDown={(event) => {
                if (event.key === "Enter" && !event.nativeEvent.isComposing) {
                  event.preventDefault();
                  apply();
                } else if (event.key === "Escape") {
                  event.currentTarget.blur();
                }
              }}
              placeholder={
                item.prompt
                  ? "What should the painted area show? Empty redoes it from the shot's prompt"
                  : "What should the painted area show?"
              }
              aria-label="What the painted area should show"
              autoComplete="off"
              spellCheck
            />
          </div>
          {blocker ? (
            <p className="mask-model blocked" role="status">
              <span>{blocker}</span>
              {alternative && (
                <button
                  type="button"
                  className="tool"
                  onClick={() => setPickedModelId(alternative.model_id)}
                  title={`Redraw this area with ${alternative.model_id} instead`}
                >
                  Use {alternative.model_id}
                </button>
              )}
            </p>
          ) : (
            choice?.model && (
              <p className="mask-model" title="Describe the light and colour around the area for a closer match. Soft brush edges blend the new picture in.">
                Redrawn with <b>{choice.model.model_id}</b>. Only the painted area changes.
              </p>
            )
          )}
          {!blocker && routeIsCore(choice?.model?.route ?? null) && (
            <p className="mask-model" data-inpaint-worker-note>
              {workerRunNote("the native core does not take a painted area or a base picture")}
            </p>
          )}
          <div className="mask-group" role="toolbar" aria-label="Brush tools">
            <ToolButton title="Brush (B), right-click erases" on={brushActive} onClick={() => setTool("brush")}>
              <Brush size={16} />
              <span className="mask-tool-label">Brush</span>
            </ToolButton>
            <ToolButton title="Eraser (E), right-click paints" on={eraserActive} onClick={() => setTool("eraser")}>
              <Eraser size={16} />
              <span className="mask-tool-label">Eraser</span>
            </ToolButton>
            <ToolButton
              title="Move (H), or hold Space, or drag with the middle button"
              on={panning}
              onClick={() => setTool((t) => (t === "pan" ? "brush" : "pan"))}
            >
              <Hand size={16} />
              <span className="mask-tool-label">Move</span>
            </ToolButton>
          </div>

          <label className="mask-slider" title="Brush size on screen ( [ and ] ). Zoom in for a finer stroke.">
            Brush size
            <input
              type="range"
              min={SIZE_MIN}
              max={SIZE_MAX}
              step={1}
              value={size}
              onChange={(event) => setSize(Number(event.target.value))}
              aria-label="Brush size"
            />
            <b>{size}</b>
          </label>
          <label className="mask-slider" title="Edge hardness: 100 is a crisp edge, lower fades the rim">
            Hardness
            <input
              type="range"
              min={0}
              max={100}
              step={5}
              value={hardness}
              onChange={(event) => setHardness(Number(event.target.value))}
              aria-label="Brush hardness"
            />
            <b>{hardness}%</b>
          </label>

          <div className="mask-group">
            <ToolButton title="Undo (Ctrl+Z)" disabled={history.ops.length === 0} onClick={undo}>
              <Undo2 size={16} />
            </ToolButton>
            <ToolButton title="Redo (Ctrl+Y)" disabled={history.redo.length === 0} onClick={redo}>
              <Redo2 size={16} />
            </ToolButton>
            <ToolButton title="Invert the mask (I): everything painted becomes kept and the rest repainted" onClick={invert}>
              <Contrast size={16} />
              <span className="mask-tool-label">Invert</span>
            </ToolButton>
            <ToolButton title="Clear the mask" disabled={!painted} onClick={clear}>
              <Trash2 size={16} />
              <span className="mask-tool-label">Clear mask</span>
            </ToolButton>
          </div>

          <div className="mask-group">
            <ToolButton
              title={
                display === "tint"
                  ? "The mask is red rubylith over the picture; switch to a difference blend (T)"
                  : "The mask is a difference blend; switch to red rubylith (T)"
              }
              on={display === "difference"}
              onClick={swapDisplay}
            >
              <Blend size={16} />
              <span className="mask-tool-label">{display === "tint" ? "Red mask" : "Difference"}</span>
            </ToolButton>
          </div>

          <div className="mask-actions">
            <button type="button" className="tool" onClick={onClose}>Cancel</button>
            <button
              type="button"
              className="mask-apply"
              onClick={apply}
              disabled={!picture || !painted || !!blocker}
              title={blocker ?? "Redraw the painted area (Ctrl+Enter)"}
            >
              <Check size={15} />
              Apply Repaint
            </button>
          </div>
        </div>
      </div>
    </div>,
    document.body
  );
}
