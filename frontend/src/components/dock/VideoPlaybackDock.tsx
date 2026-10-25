// Playback dock for a selected video node: play/pause transport with a
// 0-to-124 frame scrubber (Session 2's TimelineScrubber) over a dual-channel
// stereo waveform track (WaveformTrack) synced to the transport playhead.
import { useState } from "react";
import { Clapperboard } from "lucide-react";
import { TimelineScrubber } from "@/components/canvas/TimelineScrubber";
import { WaveformTrack } from "@/components/canvas/WaveformTrack";
import type { CanvasNode } from "@/types/canvas";

/** Mission default: frames 0..124 (125 frames). */
export const DEFAULT_FRAME_COUNT = 125;
export const DEFAULT_FPS = 24;

export interface VideoPlaybackDockProps {
  node: CanvasNode;
  /** Total frames (default 125 -> valid indices 0..124). */
  frameCount?: number;
  fps?: number;
  /** Controlled frame index; omitted falls back to internal transport state. */
  currentFrame?: number;
  onFrameChange?: (frame: number) => void;
  className?: string;
}

export function VideoPlaybackDock({
  node,
  frameCount = DEFAULT_FRAME_COUNT,
  fps = DEFAULT_FPS,
  currentFrame: frameProp,
  onFrameChange,
  className,
}: VideoPlaybackDockProps) {
  const [internalFrame, setInternalFrame] = useState(0);
  const frame = frameProp !== undefined ? frameProp : internalFrame;

  const setFrame = (next: number) => {
    setInternalFrame(next);
    onFrameChange?.(next);
  };

  const lastIndex = Math.max(0, frameCount - 1);
  const progress = lastIndex > 0 ? frame / lastIndex : 0;

  return (
    <div className={className}>
      <div className="mb-1.5 flex items-center justify-between gap-3">
        <div className="flex min-w-0 items-center gap-2">
          <Clapperboard className="h-3.5 w-3.5 shrink-0 text-primary" />
          <span className="truncate text-xs font-medium text-foreground">
            {node.title}
          </span>
          <span className="shrink-0 rounded border border-border/60 bg-secondary/60 px-1.5 py-0.5 font-mono text-[9px] uppercase tracking-wider text-muted-foreground">
            Video Node
          </span>
        </div>
        <span className="shrink-0 font-mono text-[10px] text-muted-foreground">
          Frame {frame} / {lastIndex}
        </span>
      </div>

      <TimelineScrubber
        frameCount={frameCount}
        fps={fps}
        currentFrame={frame}
        onFrameChange={setFrame}
      />

      {/* Dual-channel audio: playhead follows the transport; seek drags it. */}
      <WaveformTrack
        src={node.audioUrl}
        progress={progress}
        onSeek={(fraction) => setFrame(Math.round(fraction * lastIndex))}
        height={44}
        className="mt-1"
      />
    </div>
  );
}
