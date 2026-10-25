import {
  useCallback,
  useEffect,
  useRef,
  type PointerEvent as ReactPointerEvent,
  type ReactNode,
} from "react";
import type { CanvasNode } from "@/types/canvas";
import { useCanvasStore } from "@/store/useCanvasStore";
import { cn } from "@/lib/utils";

/** Interactive descendants that must never start a card drag. */
const INTERACTIVE_SELECTOR =
  "button, video, input, textarea, select, a, [role='slider'], [role='button']";

interface NodeCardProps {
  node: CanvasNode;
  selected: boolean;
  children: ReactNode;
  className?: string;
}

/**
 * Draggable card shell for canvas nodes.
 *
 * Renders at the node's world position inside the transformed stage layer
 * (absolute left/top, fixed width/height so ConnectionLines anchors stay
 * exact). Left-button drag moves the node via `moveNode` with screen deltas
 * divided by the rendered scale, so the card tracks the cursor pixel-for-
 * pixel at any zoom; writes are coalesced to one store write per animation
 * frame. Presses on interactive descendants select the card but never drag.
 * Selection paints the electric cyan border plus the neon glow.
 */
export function NodeCard({ node, selected, children, className }: NodeCardProps) {
  const moveNode = useCanvasStore((s) => s.moveNode);
  const selectNode = useCanvasStore((s) => s.selectNode);

  const dragRef = useRef<{
    pointerId: number;
    startX: number;
    startY: number;
    originX: number;
    originY: number;
    /** Rendered px per world unit at drag start (the stage's zoom). */
    scale: number;
  } | null>(null);
  const posRef = useRef({ x: node.x, y: node.y });
  const rafRef = useRef(0);

  const flushMove = useCallback(() => {
    rafRef.current = 0;
    if (dragRef.current !== null) {
      moveNode(node.id, posRef.current.x, posRef.current.y);
    }
  }, [moveNode, node.id]);

  useEffect(
    () => () => {
      if (rafRef.current !== 0) cancelAnimationFrame(rafRef.current);
    },
    []
  );

  const onPointerDown = (event: ReactPointerEvent<HTMLDivElement>) => {
    // Keep the press away from the stage so it never starts a pan or a
    // background clear while the pointer is over this card.
    event.stopPropagation();
    if (event.button !== 0) return;
    selectNode(node.id);
    if ((event.target as HTMLElement).closest(INTERACTIVE_SELECTOR)) return;
    event.currentTarget.setPointerCapture(event.pointerId);
    // Effective rendered scale (bounding rect includes the stage transform);
    // pointer deltas are screen px, node positions are world units.
    const rect = event.currentTarget.getBoundingClientRect();
    const scale = rect.width > 0 ? rect.width / node.width : 1;
    dragRef.current = {
      pointerId: event.pointerId,
      startX: event.clientX,
      startY: event.clientY,
      originX: node.x,
      originY: node.y,
      scale,
    };
    posRef.current = { x: node.x, y: node.y };
  };

  const onPointerMove = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (drag === null || event.pointerId !== drag.pointerId) return;
    const inverseScale = drag.scale > 0 ? 1 / drag.scale : 1;
    posRef.current = {
      x: drag.originX + (event.clientX - drag.startX) * inverseScale,
      y: drag.originY + (event.clientY - drag.startY) * inverseScale,
    };
    if (rafRef.current === 0) rafRef.current = requestAnimationFrame(flushMove);
  };

  const endDrag = (event: ReactPointerEvent<HTMLDivElement>) => {
    const drag = dragRef.current;
    if (drag === null || event.pointerId !== drag.pointerId) return;
    dragRef.current = null;
    if (rafRef.current !== 0) {
      cancelAnimationFrame(rafRef.current);
      rafRef.current = 0;
    }
    moveNode(node.id, posRef.current.x, posRef.current.y);
  };

  return (
    <div
      data-node-id={node.id}
      aria-selected={selected}
      className={cn(
        "absolute flex cursor-grab touch-none select-none flex-col overflow-hidden rounded-lg border bg-card/95 text-left shadow-md backdrop-blur-sm transition-shadow active:cursor-grabbing",
        selected
          ? "z-20 border-telemetry-cyan shadow-neon-cyan"
          : "z-10 border-border hover:border-primary/50 hover:shadow-lg",
        className
      )}
      style={{
        left: node.x,
        top: node.y,
        width: node.width,
        height: node.height,
      }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={endDrag}
      onPointerCancel={endDrag}
    >
      {children}
    </div>
  );
}
