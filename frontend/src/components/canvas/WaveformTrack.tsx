import { useCallback, useEffect, useRef, useState } from "react";
import { AudioLines } from "lucide-react";
import { cn } from "@/lib/utils";

/** Min/max envelope per bucket for each channel, amplitudes normalized 0..1. */
export interface StereoPeaks {
  minL: Float32Array;
  maxL: Float32Array;
  minR: Float32Array;
  maxR: Float32Array;
}

const BUCKET_COUNT = 2048;

interface WaveformTrackProps {
  /** Precomputed peaks; takes priority over decoding `src`. */
  peaks?: StereoPeaks | null;
  /** Audio URL (e.g. FL2VA speech output) decoded locally for visualization. */
  src?: string;
  /** Playhead position 0..1 — driven by the timeline transport. */
  progress?: number;
  onSeek?: (fraction: number) => void;
  className?: string;
  /** Track height in px (default 64). */
  height?: number;
}

function clamp01(v: number): number {
  return Math.min(1, Math.max(0, v));
}

function computePeaks(buffer: AudioBuffer, buckets: number): StereoPeaks {
  const mk = () => new Float32Array(buckets).fill(0);
  const peaks: StereoPeaks = { minL: mk(), maxL: mk(), minR: mk(), maxR: mk() };

  const extract = (channel: Float32Array, minOut: Float32Array, maxOut: Float32Array) => {
    const per = Math.max(1, Math.floor(channel.length / buckets));
    for (let b = 0; b < buckets; b++) {
      const start = b * per;
      const end = Math.min(channel.length, start + per);
      let lo = 0;
      let hi = 0;
      for (let i = start; i < end; i++) {
        const v = channel[i];
        if (v < lo) lo = v;
        if (v > hi) hi = v;
      }
      minOut[b] = lo;
      maxOut[b] = hi;
    }
  };

  extract(buffer.getChannelData(0), peaks.minL, peaks.maxL);
  if (buffer.numberOfChannels > 1) {
    extract(buffer.getChannelData(1), peaks.minR, peaks.maxR);
  } else {
    // Mono source: mirror the left channel so the layout stays dual-lane.
    peaks.minR.set(peaks.minL);
    peaks.maxR.set(peaks.maxL);
  }

  let peak = 0;
  for (const arr of [peaks.minL, peaks.maxL, peaks.minR, peaks.maxR]) {
    for (let i = 0; i < arr.length; i++) {
      const m = Math.max(Math.abs(arr[i]), 0);
      if (m > peak) peak = m;
    }
  }
  const scale = 1 / Math.max(0.02, peak); // keep silent tracks from amplifying noise
  for (const arr of [peaks.minL, peaks.maxL, peaks.minR, peaks.maxR]) {
    for (let i = 0; i < arr.length; i++) arr[i] *= scale;
  }
  return peaks;
}

/**
 * Dual-channel waveform lane (FL2VA speech / audio).
 *
 * Left channel rides the top lane in Violet Studio, right channel the bottom
 * in Electric Cyan, split by a hairline around the playhead axis. The played
 * region is full-opacity; the remainder drops to ~1/3. Redraws hit only the
 * canvas — pointer seeks report fractions back via onSeek.
 */
export function WaveformTrack({
  peaks = null,
  src,
  progress = 0,
  onSeek,
  className,
  height = 64,
}: WaveformTrackProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const containerRef = useRef<HTMLDivElement>(null);
  const sizeRef = useRef({ w: 0, dpr: 1 });
  const [decoded, setDecoded] = useState<StereoPeaks | null>(null);
  const seekingRef = useRef(false);

  const data = peaks ?? decoded;
  const progressRef = useRef(progress);
  progressRef.current = progress;

  // Decode an audio URL into stereo peaks; precomputed `peaks` always win.
  useEffect(() => {
    if (peaks || !src) {
      setDecoded(null);
      return;
    }
    let disposed = false;
    const controller = new AbortController();
    let ctx: AudioContext | null = null;
    (async () => {
      try {
        const res = await fetch(src, { signal: controller.signal });
        const bytes = await res.arrayBuffer();
        ctx = new AudioContext();
        const buffer = await ctx.decodeAudioData(bytes);
        if (!disposed) setDecoded(computePeaks(buffer, BUCKET_COUNT));
      } catch {
        // Aborted fetch or undecodable container — leave the lane empty.
      } finally {
        void ctx?.close();
      }
    })();
    return () => {
      disposed = true;
      controller.abort();
    };
  }, [peaks, src]);

  const draw = useCallback(() => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const { w, dpr } = sizeRef.current;
    const h = height;
    if (w === 0) return;
    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    const mid = h / 2;
    const gap = 2;
    const laneH = (h - gap) / 2;
    const x = clamp01(progressRef.current) * w;

    // Center hairline across the split gap.
    ctx.fillStyle = "rgba(148, 163, 184, 0.25)";
    ctx.fillRect(0, mid - gap / 2, w, gap);

    if (!data) return;

    const buckets = data.maxL.length;
    const drawLane = (
      mins: Float32Array,
      maxs: Float32Array,
      baseline: number,
      color: string
    ) => {
      ctx.fillStyle = color;
      for (let px = 0; px < w; px++) {
        const b = Math.min(buckets - 1, Math.floor((px / w) * buckets));
        const hi = maxs[b];
        const lo = mins[b];
        const top = baseline - hi * laneH;
        const barH = Math.max(1, (hi - lo) * laneH);
        ctx.fillRect(px, top, 1, barH);
      }
    };

    const dim = (color: string) => `${color}55`; // 1/3 alpha hex suffix

    // Unplayed tail first (dim), then the played head over it (full).
    ctx.save();
    ctx.beginPath();
    ctx.rect(x, 0, w - x, h);
    ctx.clip();
    drawLane(data.minL, data.maxL, laneH, dim("#8b5cf6"));
    drawLane(data.minR, data.maxR, mid + gap / 2 + laneH, dim("#06b6d4"));
    ctx.restore();
    ctx.save();
    ctx.beginPath();
    ctx.rect(0, 0, x, h);
    ctx.clip();
    drawLane(data.minL, data.maxL, laneH, "#8b5cf6");
    drawLane(data.minR, data.maxR, mid + gap / 2 + laneH, "#06b6d4");
    ctx.restore();

    // Playhead
    ctx.fillStyle = "rgba(248, 250, 252, 0.95)";
    ctx.fillRect(x - 0.75, 0, 1.5, h);
  }, [data, height]);

  useEffect(() => {
    const el = containerRef.current;
    if (!el) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width === 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: rect.width, dpr };
      const canvas = canvasRef.current;
      if (canvas) {
        canvas.width = Math.round(rect.width * dpr);
        canvas.height = Math.round(height * dpr);
      }
      draw();
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [draw, height]);

  useEffect(() => {
    draw();
  }, [draw, progress]);

  const fractionFromPointer = (clientX: number): number => {
    const el = containerRef.current;
    if (!el) return 0;
    const rect = el.getBoundingClientRect();
    if (rect.width === 0) return 0;
    return clamp01((clientX - rect.left) / rect.width);
  };

  const onPointerDown = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!onSeek || !data) return;
    e.currentTarget.setPointerCapture(e.pointerId);
    seekingRef.current = true;
    onSeek(fractionFromPointer(e.clientX));
  };

  const onPointerMove = (e: React.PointerEvent<HTMLDivElement>) => {
    if (!seekingRef.current || !onSeek) return;
    onSeek(fractionFromPointer(e.clientX));
  };

  const onPointerUp = () => {
    seekingRef.current = false;
  };

  return (
    <div
      ref={containerRef}
      className={cn(
        "relative overflow-hidden rounded-lg border border-border bg-card/80 px-1 backdrop-blur-sm",
        onSeek && data ? "cursor-pointer touch-none" : "cursor-default",
        className
      )}
      style={{ height }}
      onPointerDown={onPointerDown}
      onPointerMove={onPointerMove}
      onPointerUp={onPointerUp}
      onPointerCancel={onPointerUp}
    >
      <canvas ref={canvasRef} className="h-full w-full" />
      {!data && (
        <div className="absolute inset-0 flex items-center justify-center gap-2">
          <AudioLines className="h-3.5 w-3.5 text-muted-foreground/60" />
          <span className="font-mono text-[10px] text-muted-foreground/70">
            {src ? "Decoding audio…" : "No audio track"}
          </span>
        </div>
      )}
    </div>
  );
}
