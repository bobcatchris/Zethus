import { memo, useMemo } from "react";
import { cn } from "@/lib/utils";

/**
 * Scalable background dot matrix for the spatial canvas.
 *
 * Two radial-gradient layers, both painted with `var(--studio-800)` dots on a
 * `var(--canvas-matte)` surface:
 *
 * - a minor pitch (24 world units) that crossfades out as zoom-out would
 *   smear its dots into mush (screen pitch below the dot diameter),
 * - a major pitch (120 world units, 5x the minor) that stays legible across
 *   the whole 0.15x - 3.0x zoom range and reads as the structural lattice.
 *
 * The pattern is pure CSS background sizing/positioning: no per-dot DOM, no
 * canvas rasterization, and one style recalculation per transform commit.
 * Background position tracks the pan offset modulo the pitch so the dots
 * travel with the world, and the dot radius stays constant in screen pixels
 * (Figma-style) instead of scaling with zoom.
 */

/** World-space pitch of the minor dot lattice. */
const MINOR_PITCH = 24;
/** World-space pitch of the major dot lattice (5x the minor). */
const MAJOR_PITCH = MINOR_PITCH * 5;
/** Minor dots fade in once their screen pitch clears this many pixels. */
const MINOR_FADE_IN_PX = 10;
/** Minor dots are fully opaque at/above this screen pitch. */
const MINOR_FADE_FULL_PX = 22;
/** Screen-space dot radii in pixels. */
const MINOR_DOT_PX = 1;
const MAJOR_DOT_PX = 1.5;

interface CanvasGridProps {
  /** Current viewport transform (pan px, zoom scale). */
  panX: number;
  panY: number;
  zoom: number;
  className?: string;
}

function pitchStyle(pitchWorld: number, dotPx: number, panX: number, panY: number, zoom: number) {
  const pitchScreen = pitchWorld * zoom;
  return {
    backgroundImage: `radial-gradient(circle, var(--studio-800) ${dotPx}px, transparent ${dotPx}px)`,
    backgroundSize: `${pitchScreen}px ${pitchScreen}px`,
    backgroundPosition: `${panX % pitchScreen}px ${panY % pitchScreen}px`,
  } as const;
}

export const CanvasGrid = memo(function CanvasGrid({
  panX,
  panY,
  zoom,
  className,
}: CanvasGridProps) {
  const minorPitchScreen = MINOR_PITCH * zoom;

  const minorStyle = useMemo(
    () => pitchStyle(MINOR_PITCH, MINOR_DOT_PX, panX, panY, zoom),
    [panX, panY, zoom],
  );
  const majorStyle = useMemo(
    () => pitchStyle(MAJOR_PITCH, MAJOR_DOT_PX, panX, panY, zoom),
    [panX, panY, zoom],
  );

  // Crossfade window: invisible when smeared, solid once cleanly separable.
  const minorOpacity = Math.min(
    1,
    Math.max(0, (minorPitchScreen - MINOR_FADE_IN_PX) / (MINOR_FADE_FULL_PX - MINOR_FADE_IN_PX)),
  );

  return (
    <div
      aria-hidden="true"
      className={cn("pointer-events-none absolute inset-0 overflow-hidden", className)}
      style={{ backgroundColor: "var(--canvas-matte)" }}
    >
      <div className="absolute inset-0" style={{ ...majorStyle }} />
      {minorOpacity > 0.01 && (
        <div className="absolute inset-0" style={{ ...minorStyle, opacity: minorOpacity }} />
      )}
    </div>
  );
});
