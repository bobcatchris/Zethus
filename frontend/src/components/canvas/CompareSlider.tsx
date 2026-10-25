import { useCallback, useEffect, useRef } from "react";
import { GripVertical } from "lucide-react";
import { cn } from "@/lib/utils";

interface CompareSliderProps {
  /** Base layer (left of divider) — current render, later seed, etc. */
  a: string;
  /** Comparison layer (right of divider) — reference image, earlier seed. */
  b: string;
  labelA?: string;
  labelB?: string;
  /** Initial divider position, percent from left (default 50). */
  initialPosition?: number;
  /** Optional width/height ratio; omit to fill the parent box. */
  aspect?: number;
  onPositionChange?: (percent: number) => void;
  className?: string;
}

/**
 * Split-screen A/B comparison with a draggable vertical divider.
 *
 * Layer B is revealed right of the divider via clip-path; dragging mutates
 * styles through refs (no re-render per pointer move). The handle is a real
 * slider for keyboard users: arrows nudge 1% (Shift: 10%), Home/End snap.
 */
export function CompareSlider({
  a,
  b,
  labelA = "A",
  labelB = "B",
  initialPosition = 50,
  aspect,
  onPositionChange,
  className,
}: CompareSliderProps) {
  const containerRef = useRef<HTMLDivElement>(null);
  const dividerRef = useRef<HTMLDivElement>(null);
  const clipRef = useRef<HTMLDivElement>(null);
  const handleRef = useRef<HTMLButtonElement>(null);
  const posRef = useRef(Math.min(100, Math.max(0, initialPosition)));
  const draggingRef = useRef(false);

  const applyPosition = useCallback(
    (percent: number) => {
      const p = Math.min(100, Math.max(0, percent));
      posRef.current = p;
      if (dividerRef.current) dividerRef.current.style.left = `${p}%`;
      if (clipRef.current) clipRef.current.style.clipPath = `inset(0 0 0 ${p}%)`;
      handleRef.current?.setAttribute("aria-valuenow", String(Math.round(p)));
      onPositionChange?.(p);
    },
    [onPositionChange]
  );

  useEffect(() => {
    applyPosition(posRef.current);
  }, [applyPosition]);

  const onDividerPointerDown = (e: React.PointerEvent<HTMLElement>) => {
    e.currentTarget.setPointerCapture(e.pointerId);
    draggingRef.current = true;
  };

  const onDividerPointerMove = (e: React.PointerEvent<HTMLElement>) => {
    if (!draggingRef.current) return;
    const el = containerRef.current;
    if (!el) return;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0) return;
    applyPosition(((e.clientX - rect.left) / rect.width) * 100);
  };

  const onDividerPointerUp = () => {
    draggingRef.current = false;
  };

  const onHandleKeyDown = (e: React.KeyboardEvent<HTMLButtonElement>) => {
    const stride = e.shiftKey ? 10 : 1;
    switch (e.key) {
      case "ArrowLeft":
        e.preventDefault();
        applyPosition(posRef.current - stride);
        break;
      case "ArrowRight":
        e.preventDefault();
        applyPosition(posRef.current + stride);
        break;
      case "Home":
        e.preventDefault();
        applyPosition(0);
        break;
      case "End":
        e.preventDefault();
        applyPosition(100);
        break;
      default:
        break;
    }
  };

  const chip =
    "pointer-events-none absolute top-2 rounded bg-black/60 px-1.5 py-0.5 font-mono text-[10px] uppercase tracking-wider text-white/90 backdrop-blur-sm";

  return (
    <div
      ref={containerRef}
      className={cn("relative select-none overflow-hidden bg-[var(--canvas-matte)]", className)}
      style={aspect ? { aspectRatio: aspect } : undefined}
    >
      <img
        src={a}
        alt={`${labelA} — base render`}
        draggable={false}
        className="absolute inset-0 h-full w-full object-cover"
      />
      <div ref={clipRef} className="absolute inset-0">
        <img
          src={b}
          alt={`${labelB} — comparison`}
          draggable={false}
          className="absolute inset-0 h-full w-full object-cover"
        />
      </div>

      <span className={cn(chip, "left-2")}>{labelA}</span>
      <span className={cn(chip, "right-2")}>{labelB}</span>

      <div
        ref={dividerRef}
        className="absolute inset-y-0 z-10 -translate-x-1/2 cursor-ew-resize touch-none"
        style={{ left: `${posRef.current}%`, width: 14 }}
        onPointerDown={onDividerPointerDown}
        onPointerMove={onDividerPointerMove}
        onPointerUp={onDividerPointerUp}
        onPointerCancel={onDividerPointerUp}
      >
        <div className="absolute inset-y-0 left-1/2 w-0.5 -translate-x-1/2 bg-white/90 shadow-[0_0_8px_rgba(0,0,0,0.6)]" />
        <button
          ref={handleRef}
          type="button"
          role="slider"
          aria-label="Comparison divider position"
          aria-valuemin={0}
          aria-valuemax={100}
          aria-valuenow={Math.round(posRef.current)}
          aria-orientation="vertical"
          onKeyDown={onHandleKeyDown}
          onPointerDown={onDividerPointerDown}
          onPointerMove={onDividerPointerMove}
          onPointerUp={onDividerPointerUp}
          onPointerCancel={onDividerPointerUp}
          className="absolute left-1/2 top-1/2 flex h-8 w-8 -translate-x-1/2 -translate-y-1/2 items-center justify-center rounded-full border border-white/40 bg-background/90 text-foreground shadow-lg backdrop-blur-sm transition-transform hover:scale-110 focus-visible:outline-none focus-visible:ring-2 focus-visible:ring-ring"
        >
          <GripVertical className="h-3.5 w-3.5" />
        </button>
      </div>
    </div>
  );
}
