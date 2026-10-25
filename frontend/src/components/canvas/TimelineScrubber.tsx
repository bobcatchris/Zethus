import { useCallback, useEffect, useRef, useState } from "react";
import { ChevronLeft, ChevronRight, Pause, Play } from "lucide-react";
import { cn } from "@/lib/utils";

export type PlaybackSpeed = 0.5 | 1 | 2;

const SPEEDS: PlaybackSpeed[] = [0.5, 1, 2];

interface TimelineScrubberProps {
  /** Total frames in the clip (frames * 1/fps = duration). */
  frameCount: number;
  fps: number;
  /** Zero-based frame index, controlled by the parent. */
  currentFrame: number;
  onFrameChange: (frame: number) => void;
  onPlayStateChange?: (playing: boolean) => void;
  className?: string;
}

function clampFrame(frame: number, frameCount: number): number {
  if (frameCount <= 0) return 0;
  return Math.min(frameCount - 1, Math.max(0, Math.round(frame)));
}

function formatTimecode(frame: number, fps: number): string {
  if (!Number.isFinite(fps) || fps <= 0) return "0:00.00";
  const total = frame / fps;
  const m = Math.floor(total / 60);
  const s = total - m * 60;
  return `${m}:${s.toFixed(2).padStart(5, "0")}`;
}

function isTypingTarget(target: EventTarget | null): boolean {
  const el = target as HTMLElement | null;
  if (!el) return false;
  return (
    el.tagName === "INPUT" ||
    el.tagName === "TEXTAREA" ||
    el.isContentEditable
  );
}

/**
 * Frame-exact transport + scrubber.
 *
 * Playback runs on requestAnimationFrame with a time accumulator so speed
 * changes stay drift-free; scrubbing is pointer-capture based and updates are
 * coalesced to one onFrameChange per animation frame for smooth 60 fps
 * bidirectional dragging in either direction.
 */
export function TimelineScrubber({
  frameCount,
  fps,
  currentFrame,
  onFrameChange,
  onPlayStateChange,
  className,
}: TimelineScrubberProps) {
  const [isPlaying, setIsPlaying] = useState(false);
  const [speed, setSpeed] = useState<PlaybackSpeed>(1);

  const trackRef = useRef<HTMLDivElement>(null);
  const accumulatorRef = useRef(0);
  const wasPlayingBeforeScrubRef = useRef(false);
  const scrubbingRef = useRef(false);
  const pendingFrameRef = useRef<number | null>(null);
  const rafFlushRef = useRef(0);

  const frameRef = useRef(currentFrame);
  frameRef.current = currentFrame;
  const frameCountRef = useRef(frameCount);
  frameCountRef.current = frameCount;
  const fpsRef = useRef(fps);
  fpsRef.current = fps;
  const speedRef = useRef<PlaybackSpeed>(speed);
  speedRef.current = speed;
  const onFrameChangeRef = useRef(onFrameChange);
  onFrameChangeRef.current = onFrameChange;

  const safeFrame = clampFrame(currentFrame, frameCount);
  const hasFrames = frameCount > 0;
  const progressPct =
    hasFrames && frameCount > 1 ? (safeFrame / (frameCount - 1)) * 100 : 0;

  useEffect(() => {
    onPlayStateChange?.(isPlaying);
  }, [isPlaying, onPlayStateChange]);

  // Playback loop: wall-clock delta * speed accumulated in ms, converted to
  // whole frames only when due — scrubbing and speed toggles stay frame-exact.
  useEffect(() => {
    if (!isPlaying || !hasFrames) return;
    let raf = 0;
    let lastTs = performance.now();
    const tick = (ts: number) => {
      const dt = ts - lastTs;
      lastTs = ts;
      accumulatorRef.current += dt * speedRef.current;
      const framesDue = Math.floor((accumulatorRef.current / 1000) * fpsRef.current);
      if (framesDue > 0) {
        accumulatorRef.current -= (framesDue * 1000) / fpsRef.current;
        const total = frameCountRef.current;
        onFrameChangeRef.current(
          total > 0 ? (frameRef.current + framesDue) % total : 0
        );
      }
      raf = requestAnimationFrame(tick);
    };
    raf = requestAnimationFrame(tick);
    return () => cancelAnimationFrame(raf);
  }, [isPlaying, hasFrames]);

  // Global transport keys: Space play/pause, arrows step frames.
  useEffect(() => {
    const onKeyDown = (e: KeyboardEvent) => {
      if (isTypingTarget(e.target)) return;
      if (e.code === "Space") {
        e.preventDefault();
        setIsPlaying((p) => !p);
        return;
      }
      const total = frameCountRef.current;
      if (total <= 0) return;
      const stride = e.shiftKey ? 10 : 1;
      if (e.key === "ArrowLeft") {
        e.preventDefault();
        onFrameChangeRef.current((frameRef.current - stride + total) % total);
      } else if (e.key === "ArrowRight") {
        e.preventDefault();
        onFrameChangeRef.current((frameRef.current + stride) % total);
      }
    };
    window.addEventListener("keydown", onKeyDown);
    return () => window.removeEventListener("keydown", onKeyDown);
  }, []);

  useEffect(() => {
    if (!hasFrames) setIsPlaying(false);
  }, [hasFrames]);

  const flushPendingFrame = useCallback(() => {
    rafFlushRef.current = 0;
    if (pendingFrameRef.current !== null) {
      onFrameChangeRef.current(pendingFrameRef.current);
      pendingFrameRef.current = null;
    }
  }, []);

  const frameFromPointerX = (clientX: number): number => {
    const track = trackRef.current;
    if (!track) return 0;
    const rect = track.getBoundingClientRect();
    if (rect.width === 0) return 0;
    const t = Math.min(1, Math.max(0, (clientX - rect.left) / rect.width));
    return clampFrame(t * (frameCountRef.current - 1), frameCountRef.current);
  };

  const onTrackPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!hasFrames) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    scrubbingRef.current = true;
    wasPlayingBeforeScrubRef.current = isPlaying;
    setIsPlaying(false);
    accumulatorRef.current = 0;
    pendingFrameRef.current = frameFromPointerX(e.clientX);
    if (rafFlushRef.current === 0) rafFlushRef.current = requestAnimationFrame(flushPendingFrame);
  };

  const onTrackPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!scrubbingRef.current) return;
    pendingFrameRef.current = frameFromPointerX(e.clientX);
    if (rafFlushRef.current === 0) rafFlushRef.current = requestAnimationFrame(flushPendingFrame);
  };

  const onTrackPointerUp = () => {
    if (!scrubbingRef.current) return;
    scrubbingRef.current = false;
    accumulatorRef.current = 0;
    if (wasPlayingBeforeScrubRef.current) setIsPlaying(true);
  };

  const stepFrame = (delta: number) => {
    if (!hasFrames) return;
    const total = frameCountRef.current;
    onFrameChangeRef.current((frameRef.current + delta + total) % total);
  };

  const ghostBtn =
    "flex h-6 w-6 items-center justify-center rounded text-muted-foreground transition-colors hover:bg-secondary hover:text-foreground disabled:pointer-events-none disabled:opacity-40";

  return (
    <div
      className={cn(
        "flex items-center gap-2.5 rounded-lg border border-border bg-card/80 px-2.5 py-2 backdrop-blur-sm",
        className
      )}
    >
      <button
        type="button"
        className="flex h-7 w-7 shrink-0 items-center justify-center rounded-md bg-primary/15 text-primary transition-colors hover:bg-primary/25 disabled:pointer-events-none disabled:opacity-40"
        title={isPlaying ? "Pause (Space)" : "Play (Space)"}
        disabled={!hasFrames}
        onClick={() => setIsPlaying((p) => !p)}
      >
        {isPlaying ? <Pause className="h-3.5 w-3.5" /> : <Play className="h-3.5 w-3.5" />}
      </button>

      <div className="flex shrink-0 items-center">
        <button
          type="button"
          className={ghostBtn}
          title="Previous frame (←)"
          disabled={!hasFrames}
          onClick={() => stepFrame(-1)}
        >
          <ChevronLeft className="h-3.5 w-3.5" />
        </button>
        <button
          type="button"
          className={ghostBtn}
          title="Next frame (→)"
          disabled={!hasFrames}
          onClick={() => stepFrame(1)}
        >
          <ChevronRight className="h-3.5 w-3.5" />
        </button>
      </div>

      <div className="shrink-0 font-mono text-[11px] tabular-nums text-foreground">
        Frame {hasFrames ? safeFrame + 1 : 0} / {frameCount}
      </div>
      <div className="shrink-0 font-mono text-[10px] tabular-nums text-muted-foreground">
        {formatTimecode(safeFrame, fps)}
      </div>

      <div
        ref={trackRef}
        role="slider"
        aria-label="Timeline scrubber"
        aria-valuemin={0}
        aria-valuemax={Math.max(0, frameCount - 1)}
        aria-valuenow={safeFrame}
        aria-disabled={!hasFrames}
        tabIndex={0}
        className={cn(
          "relative h-8 min-w-0 flex-1 select-none touch-none rounded border border-border bg-secondary/60",
          hasFrames ? "cursor-pointer" : "cursor-default opacity-50"
        )}
        onPointerDown={onTrackPointerDown}
        onPointerMove={onTrackPointerMove}
        onPointerUp={onTrackPointerUp}
        onPointerCancel={onTrackPointerUp}
        style={{
          backgroundImage: [
            "linear-gradient(to right, var(--studio-700) 1px, transparent 1px)",
            "repeating-linear-gradient(to right, var(--studio-800) 0, var(--studio-800) 1px, transparent 1px, transparent 14px)",
          ].join(", "),
          backgroundSize: "25% 100%, 100% 100%",
          backgroundRepeat: "no-repeat, repeat",
        }}
      >
        {/* Played region */}
        <div
          className="absolute inset-y-0 left-0 rounded-l bg-primary/25"
          style={{ width: `${progressPct}%` }}
        />
        {/* Frame-exact playhead */}
        <div
          className="absolute inset-y-0 z-10 w-0.5 -translate-x-1/2 bg-primary shadow-neon-cyan"
          style={{ left: `${progressPct}%` }}
        >
          <div className="absolute -top-1 left-1/2 h-2 w-2 -translate-x-1/2 rounded-full bg-primary ring-2 ring-background" />
        </div>
      </div>

      <div className="flex shrink-0 overflow-hidden rounded-md border border-border">
        {SPEEDS.map((s) => (
          <button
            key={s}
            type="button"
            title={`Playback speed ${s}×`}
            className={cn(
              "px-1.5 py-1 font-mono text-[10px] tabular-nums transition-colors",
              speed === s
                ? "bg-primary/20 text-primary"
                : "text-muted-foreground hover:bg-secondary hover:text-foreground"
            )}
            onClick={() => setSpeed(s)}
          >
            {s}×
          </button>
        ))}
      </div>
    </div>
  );
}
