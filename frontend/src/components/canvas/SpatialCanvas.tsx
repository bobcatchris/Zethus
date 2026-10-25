import {
  useCallback,
  useEffect,
  useRef,
  useState,
  type DragEvent as ReactDragEvent,
  type PointerEvent as ReactPointerEvent,
} from "react";
import { ImagePlus, Maximize, Minus, Plus } from "lucide-react";
import { cn } from "@/lib/utils";
import { useCanvasStore } from "@/store/useCanvasStore";
import { useZethusStore } from "@/store/useZethusStore";
import {
  boundsOfNodes,
  fitToBounds,
  screenToWorld,
  useCanvasTransform,
  MAX_ZOOM,
  MIN_ZOOM,
} from "@/hooks/useCanvasTransform";
import { CanvasGrid } from "./CanvasGrid";
import { ConnectionLines } from "./ConnectionLines";
import { ImageNode } from "./nodes/ImageNode";
import { VideoNode } from "./nodes/VideoNode";
import { dragHasFiles, ingestImageBatch, isAcceptedImageFile } from "./ingest";

/**
 * Infinite pan/zoom spatial stage.
 *
 * Gestures (PRD-class canvas behaviour):
 * - Pan: middle-button drag, or Spacebar + left-button drag.
 * - Zoom: wheel centered on the cursor, clamped to 0.15x - 3.0x.
 * - Fit to View: scales + centers the bounding box of every active node;
 *   also runs once on mount so a saved workspace opens fully visible.
 *
 * Ingestion:
 * - Drag-and-drop of PNG / JPG / WEBP from the desktop mints an image node
 *   centered under the drop cursor (world coords via `screenToWorld`).
 * - Ctrl+V with an image on the clipboard spawns a node at the viewport's
 *   world center; text fields keep their normal paste behaviour.
 * - Terminal socket events (`job_completed` / `job_failed`) reconcile the
 *   generating video node: the completed MP4 loads into the native player.
 *
 * Selection: a click on the matte clears `selectedNodeId`; a click on a node
 * selects it. Pans never select - a drag that moves further than the click
 * threshold is treated as navigation only.
 */

/** Screen px a pointer may travel before a press counts as a pan, not a click. */
const CLICK_SLOP_PX = 3;
/** Padding (screen px) around the node bounding box in Fit to View. */
const FIT_PADDING_PX = 96;

function isTypingTarget(target: EventTarget | null): boolean {
  if (!(target instanceof HTMLElement)) return false;
  return (
    target.tagName === "INPUT" ||
    target.tagName === "TEXTAREA" ||
    target.isContentEditable
  );
}

/**
 * Paste targets the canvas when the stage itself holds focus or focus has
 * fallen back to the page body - matching Figma-style global paste, while
 * any focused input elsewhere (prompt wells, drawers) keeps its own paste.
 */
function canvasOwnsFocus(container: HTMLElement): boolean {
  const active = document.activeElement;
  if (active === null) return true;
  return (
    active === container || container.contains(active) || active === document.body
  );
}

export function SpatialCanvas({ className }: { className?: string }) {
  const nodes = useCanvasStore((s) => s.nodes);
  const edges = useCanvasStore((s) => s.edges);
  const selectedNodeId = useCanvasStore((s) => s.selectedNodeId);
  const clearSelection = useCanvasStore((s) => s.clearSelection);
  const jobOutcome = useZethusStore((s) => s.jobOutcome);

  const containerRef = useRef<HTMLDivElement>(null);
  const {
    transform,
    transformRef,
    cssTransform,
    panBy,
    zoomByFactor,
    zoomTo,
    setTransform,
  } = useCanvasTransform();

  const [spaceHeld, setSpaceHeld] = useState(false);
  const spaceHeldRef = useRef(false);
  const panRef = useRef<{ lastX: number; lastY: number; travelled: number; plainLeft: boolean } | null>(null);
  const [panning, setPanning] = useState(false);
  const [dropArmed, setDropArmed] = useState(false);
  const dragDepthRef = useRef(0);

  // --- wheel zoom (non-passive: the handler must be allowed to preventDefault)
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    const onWheel = (event: WheelEvent) => {
      event.preventDefault();
      const rect = element.getBoundingClientRect();
      // Trackpad pinch sends ctrlKey; treat both gestures as zoom.
      const factor = Math.exp(-event.deltaY * (event.ctrlKey ? 0.012 : 0.0016));
      zoomByFactor(event.clientX - rect.left, event.clientY - rect.top, factor);
    };
    element.addEventListener("wheel", onWheel, { passive: false });
    return () => element.removeEventListener("wheel", onWheel);
  }, [zoomByFactor]);

  // --- Spacebar pan modifier
  useEffect(() => {
    const onKeyDown = (event: KeyboardEvent) => {
      if (event.code !== "Space" || isTypingTarget(event.target)) return;
      event.preventDefault();
      if (!spaceHeldRef.current) {
        spaceHeldRef.current = true;
        setSpaceHeld(true);
      }
    };
    const onKeyUp = (event: KeyboardEvent) => {
      if (event.code !== "Space") return;
      spaceHeldRef.current = false;
      setSpaceHeld(false);
    };
    window.addEventListener("keydown", onKeyDown);
    window.addEventListener("keyup", onKeyUp);
    return () => {
      window.removeEventListener("keydown", onKeyDown);
      window.removeEventListener("keyup", onKeyUp);
    };
  }, []);

  // --- Fit to View
  const fitToView = useCallback(() => {
    const element = containerRef.current;
    if (!element || nodes.length === 0) return;
    setTransform(
      fitToBounds(
        boundsOfNodes(nodes),
        { width: element.clientWidth, height: element.clientHeight },
        FIT_PADDING_PX,
      ),
    );
  }, [nodes, setTransform]);

  const fitRef = useRef(fitToView);
  fitRef.current = fitToView;
  // Auto-fit once on mount, after the container has a real size.
  useEffect(() => {
    const element = containerRef.current;
    if (!element) return;
    if (element.clientWidth > 0 && element.clientHeight > 0) {
      fitRef.current();
      return;
    }
    const observer = new ResizeObserver(() => fitRef.current());
    observer.observe(element);
    return () => observer.disconnect();
  }, []);

  // --- backend job lifecycle -> canvas nodes -----------------------------
  // The gateway holds a single-job lock, so a terminal outcome belongs to
  // whichever video node is generating: job_completed swaps the rendered
  // MP4 into the native player (controls + scrubbing, autoplay on load);
  // job_failed flags the error face. Re-applying a stale outcome is an
  // idempotent patch, so remounts are safe.
  useEffect(() => {
    if (!jobOutcome) return;
    const store = useCanvasStore.getState();
    const running = store.nodes.filter(
      (n) => n.type === "video" && n.status === "generating",
    );
    for (const node of running) {
      if (jobOutcome.event === "job_failed") {
        store.updateNode(node.id, { status: "error" });
        continue;
      }
      store.updateNode(node.id, {
        status: "completed",
        progressPct: 100,
        currentStep: node.totalSteps > 0 ? node.totalSteps : node.currentStep,
        ...(jobOutcome.videoUrl !== null ? { mediaUrl: jobOutcome.videoUrl } : {}),
      });
    }
  }, [jobOutcome]);

  // --- clipboard paste ingestion (Ctrl+V) --------------------------------
  // Global listener; a paste aimed at a text field never reaches the canvas,
  // and the spawned node lands at the world center of the current viewport.
  useEffect(() => {
    const onPaste = (event: ClipboardEvent) => {
      if (isTypingTarget(event.target)) return;
      const container = containerRef.current;
      if (!container || !canvasOwnsFocus(container)) return;
      const items = event.clipboardData?.items;
      if (!items) return;
      const files: File[] = [];
      for (let i = 0; i < items.length; i += 1) {
        const item = items[i];
        if (item.kind === "file" && item.type.startsWith("image/")) {
          const file = item.getAsFile();
          if (file) files.push(file);
        }
      }
      const images = files.filter(isAcceptedImageFile);
      if (images.length === 0) return;
      event.preventDefault();
      const world = screenToWorld(
        container.clientWidth / 2,
        container.clientHeight / 2,
        transformRef.current,
      );
      ingestImageBatch(images, world.x, world.y);
    };
    window.addEventListener("paste", onPaste);
    return () => window.removeEventListener("paste", onPaste);
  }, []);

  // --- desktop drag-and-drop ingestion -----------------------------------
  // dragenter/dragleave fire once per DOM descendant crossed; a depth
  // counter keeps the armed overlay stable while the cursor sweeps over
  // node cards inside the stage.
  const onDragEnter = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    event.preventDefault();
    dragDepthRef.current += 1;
    setDropArmed(true);
  }, []);

  const onDragOver = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    // preventDefault on dragover is what licenses the subsequent drop.
    event.preventDefault();
    event.dataTransfer.dropEffect = "copy";
  }, []);

  const onDragLeave = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    if (!dragHasFiles(event.dataTransfer)) return;
    event.preventDefault();
    dragDepthRef.current = Math.max(0, dragDepthRef.current - 1);
    if (dragDepthRef.current === 0) setDropArmed(false);
  }, []);

  const onDrop = useCallback((event: ReactDragEvent<HTMLDivElement>) => {
    event.preventDefault();
    dragDepthRef.current = 0;
    setDropArmed(false);
    const images = Array.from(event.dataTransfer.files).filter(isAcceptedImageFile);
    if (images.length === 0) return;
    const rect = event.currentTarget.getBoundingClientRect();
    const world = screenToWorld(
      event.clientX - rect.left,
      event.clientY - rect.top,
      transformRef.current,
    );
    ingestImageBatch(images, world.x, world.y);
  }, []);

  // --- pan gestures ---------------------------------------------------------
  // Left-drag pans the matte (a background click is a left press released
  // within the click slop); middle-drag and Space+left-drag are pure pans.
  const onPointerDown = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      if (event.button !== 0 && event.button !== 1) return;
      event.preventDefault();
      // preventDefault suppresses native focus; claim it explicitly so
      // paste (Ctrl+V) is owned by the stage after any canvas click.
      event.currentTarget.focus();
      event.currentTarget.setPointerCapture(event.pointerId);
      panRef.current = {
        lastX: event.clientX,
        lastY: event.clientY,
        travelled: 0,
        plainLeft: event.button === 0 && !spaceHeldRef.current,
      };
      setPanning(true);
    },
    [],
  );

  const onPointerMove = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const pan = panRef.current;
      if (!pan) return;
      const dx = event.clientX - pan.lastX;
      const dy = event.clientY - pan.lastY;
      pan.lastX = event.clientX;
      pan.lastY = event.clientY;
      pan.travelled += Math.abs(dx) + Math.abs(dy);
      panBy(dx, dy);
    },
    [panBy],
  );

  const endPan = useCallback(
    (event: ReactPointerEvent<HTMLDivElement>) => {
      const pan = panRef.current;
      if (!pan) return;
      panRef.current = null;
      setPanning(false);
      if (event.currentTarget.hasPointerCapture(event.pointerId)) {
        event.currentTarget.releasePointerCapture(event.pointerId);
      }
      // A plain left press on the matte that never became a pan is a
      // background click: clear the selection.
      if (pan.plainLeft && pan.travelled <= CLICK_SLOP_PX) {
        clearSelection();
      }
    },
    [clearSelection],
  );

  const zoomPercent = Math.round(transform.zoom * 100);

  return (
    <div
      ref={containerRef}
      tabIndex={0}
      aria-label="Spatial canvas"
      className={cn(
        "relative h-full w-full overflow-hidden outline-none",
        spaceHeld || panning ? (panning ? "cursor-grabbing" : "cursor-grab") : "cursor-default",
        className,
      )}
      style={{ backgroundColor: "var(--canvas-matte)" }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endPan}
      onPointerCancel={endPan}
      onDragEnter={onDragEnter}
      onDragOver={onDragOver}
      onDragLeave={onDragLeave}
      onDrop={onDrop}
      onContextMenu={(event) => event.preventDefault()}
    >
      <CanvasGrid panX={transform.x} panY={transform.y} zoom={transform.zoom} />

      {/* World layer: nodes + edges live in world coordinates. */}
      <div
        className="absolute left-0 top-0"
        style={{ transform: cssTransform, transformOrigin: "0 0" }}
      >
        <ConnectionLines nodes={nodes} edges={edges} zoom={transform.zoom} activeNodeId={selectedNodeId} />
        {nodes.map((node) =>
          node.type === "image" ? (
            <ImageNode key={node.id} node={node} />
          ) : (
            <VideoNode key={node.id} node={node} />
          ),
        )}
      </div>

      {/* Drop affordance while a desktop file drag is armed over the stage. */}
      {dropArmed && (
        <div className="pointer-events-none absolute inset-0 z-30" aria-hidden="true">
          <div className="absolute inset-3 rounded-xl border-2 border-dashed border-primary/70 bg-primary/5" />
          <div className="absolute left-1/2 top-1/2 flex -translate-x-1/2 -translate-y-1/2 items-center gap-2 rounded-lg border border-primary/60 bg-background/95 px-4 py-2 text-xs font-semibold text-foreground shadow-lg">
            <ImagePlus className="size-4 text-primary" />
            Drop PNG / JPG / WEBP onto the canvas
          </div>
        </div>
      )}

      {/* Viewport controls */}
      <div className="absolute bottom-3 right-3 flex items-center gap-1 rounded-lg border bg-background/90 p-1 shadow-md backdrop-blur">
        <button
          type="button"
          aria-label="Zoom out"
          className="rounded p-1.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          onClick={() => {
            const element = containerRef.current;
            if (!element) return;
            zoomTo(element.clientWidth / 2, element.clientHeight / 2, transformRef.current.zoom / 1.25);
          }}
        >
          <Minus className="size-4" />
        </button>
        <span className="w-12 text-center text-xs tabular-nums text-muted-foreground">
          {zoomPercent}%
        </span>
        <button
          type="button"
          aria-label="Zoom in"
          className="rounded p-1.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          onClick={() => {
            const element = containerRef.current;
            if (!element) return;
            zoomTo(element.clientWidth / 2, element.clientHeight / 2, transformRef.current.zoom * 1.25);
          }}
        >
          <Plus className="size-4" />
        </button>
        <div className="mx-0.5 h-4 w-px bg-studio-800" />
        <button
          type="button"
          aria-label="Fit to view"
          title="Fit to view"
          className="rounded p-1.5 text-muted-foreground transition-colors hover:bg-accent hover:text-foreground"
          onClick={fitToView}
        >
          <Maximize className="size-4" />
        </button>
      </div>

      <span className="sr-only" aria-live="polite">
        {`Canvas zoom ${zoomPercent} percent, ${nodes.length} nodes, zoom range ${Math.round(MIN_ZOOM * 100)} to ${Math.round(MAX_ZOOM * 100)} percent`}
      </span>
    </div>
  );
}
