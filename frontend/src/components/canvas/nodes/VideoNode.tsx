import { useEffect, useRef } from "react";
import { AlertTriangle, AudioLines, Film } from "lucide-react";
import type { CanvasNode } from "@/types/canvas";
import { useCanvasStore } from "@/store/useCanvasStore";
import { useZethusStore, type LatentFrame } from "@/store/useZethusStore";
import { WaveformTrack } from "@/components/canvas/WaveformTrack";
import { NodeCard } from "./NodeCard";
import { NodeHeader } from "./NodeHeader";

const RUNNING_PHASES = new Set(["loading", "denoising", "decoding_vae"]);

/**
 * Node-local latent preview surface. Draws the 10 fps binary frames from the
 * shared WebSocket preview buffer straight onto a canvas via drawImage — the
 * React render path is never touched while the stream is live. The start-frame
 * poster (source still conditioning) shows underneath until the first live
 * frame lands.
 */
function LatentNodePreview({ posterUrl }: { posterUrl?: string }) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const posterRef = useRef<HTMLImageElement>(null);
  const engineRef = useRef({ seenVersion: -1, decoding: false, disposed: false });

  useEffect(() => {
    const s = engineRef.current;
    s.disposed = false;

    const drawFrame = async (frame: LatentFrame) => {
      if (s.decoding || s.disposed) return;
      s.decoding = true;
      let bitmap: ImageBitmap | null = null;
      try {
        bitmap = await createImageBitmap(frame.blob);
      } catch {
        bitmap = null;
      }
      s.decoding = false;
      if (s.disposed) {
        bitmap?.close();
        return;
      }
      if (bitmap === null) return;

      const canvas = canvasRef.current;
      const ctx = canvas?.getContext("2d");
      if (canvas && ctx && canvas.clientWidth > 0) {
        const dpr = Math.min(window.devicePixelRatio || 1, 2);
        const w = canvas.clientWidth;
        const h = canvas.clientHeight;
        const bw = Math.round(w * dpr);
        const bh = Math.round(h * dpr);
        if (canvas.width !== bw) canvas.width = bw;
        if (canvas.height !== bh) canvas.height = bh;
        ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
        ctx.fillStyle = "#050507";
        ctx.fillRect(0, 0, w, h);
        const scale = Math.min(w / bitmap.width, h / bitmap.height);
        const dw = bitmap.width * scale;
        const dh = bitmap.height * scale;
        ctx.imageSmoothingEnabled = true;
        ctx.imageSmoothingQuality = "high";
        ctx.drawImage(bitmap, (w - dw) / 2, (h - dh) / 2, dw, dh);
      }
      bitmap.close();
      if (posterRef.current) posterRef.current.style.opacity = "0";
    };

    const store = useZethusStore.getState();
    if (store.latentFrame && store.frameVersion !== s.seenVersion) {
      s.seenVersion = store.frameVersion;
      void drawFrame(store.latentFrame);
    }

    const unsubscribe = useZethusStore.subscribe((state) => {
      if (state.frameVersion === s.seenVersion) return;
      s.seenVersion = state.frameVersion;
      if (state.latentFrame) void drawFrame(state.latentFrame);
    });

    return () => {
      unsubscribe();
      s.disposed = true;
    };
  }, []);

  return (
    <div className="relative min-h-0 w-full flex-1 overflow-hidden bg-[var(--canvas-matte)]">
      {posterUrl && (
        <img
          ref={posterRef}
          src={posterUrl}
          alt=""
          draggable={false}
          className="pointer-events-none absolute inset-0 h-full w-full object-contain transition-opacity duration-300"
        />
      )}
      <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" />
    </div>
  );
}

/**
 * Video node. While generating it shows the live latent stream with a step
 * counter and iteration time; once complete it becomes an HTML5 player with
 * transport controls and a dual-channel waveform indicator for FL2VA audio.
 */
export function VideoNode({ node }: { node: CanvasNode }) {
  const selected = useCanvasStore((s) => s.selectedNodeId === node.id);
  const telemetry = useZethusStore((s) => s.telemetry);

  const generating = node.status === "generating";
  const live = telemetry !== null && RUNNING_PHASES.has(telemetry.status);

  // Single-job hardware lock: the running telemetry belongs to whichever node
  // is generating — prefer it over the node's last persisted step fields.
  const step = live ? telemetry.step : node.currentStep;
  const totalSteps = live ? telemetry.total_steps : node.totalSteps;
  const stepTimeS =
    live && telemetry.step_time_s > 0 ? telemetry.step_time_s : node.stepTimeS;
  const progressPct =
    live && totalSteps > 0
      ? Math.max(node.progressPct, (step / totalSteps) * 100)
      : node.progressPct;

  const headerNode: CanvasNode = {
    ...node,
    currentStep: step,
    totalSteps,
    stepTimeS,
    progressPct,
  };

  return (
    <NodeCard node={node} selected={selected}>
      <NodeHeader node={headerNode} />

      {generating ? (
        <div className="relative flex min-h-0 flex-1 flex-col">
          <LatentNodePreview posterUrl={node.previewUrl} />
          <div className="absolute inset-x-0 top-0 h-0.5 bg-white/10">
            <div
              className="h-full bg-telemetry-cyan transition-[width] duration-300"
              style={{ width: `${Math.min(100, Math.max(0, progressPct))}%` }}
            />
          </div>
          <div className="absolute left-2 top-2 flex items-center gap-1.5 rounded bg-black/55 px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider text-telemetry-cyan backdrop-blur-sm">
            <span className="size-1.5 animate-pulse rounded-full bg-telemetry-cyan" />
            LIVE 10 FPS
          </div>
        </div>
      ) : node.status === "error" ? (
        <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1.5 bg-[var(--canvas-matte)]">
          <AlertTriangle className="size-4 text-telemetry-crimson" />
          <span className="font-mono text-[10px] uppercase tracking-wider text-[var(--hud-alarm-text)]">
            Render failed
          </span>
        </div>
      ) : node.mediaUrl ? (
        <video
          controls
          autoPlay
          playsInline
          preload="metadata"
          poster={node.previewUrl}
          src={node.mediaUrl}
          className="min-h-0 w-full flex-1 bg-[var(--canvas-matte)] object-contain"
        />
      ) : (
        <div className="flex min-h-0 flex-1 flex-col items-center justify-center gap-1.5 bg-[var(--canvas-matte)]">
          <Film className="size-4 text-muted-foreground/50" />
          <span className="font-mono text-[10px] uppercase tracking-wider text-muted-foreground/70">
            {node.status === "idle" ? `Awaiting render · ${node.aspectRatio}` : node.aspectRatio}
          </span>
        </div>
      )}

      <div className="shrink-0 border-t border-border/60 p-1">
        {node.audioUrl ? (
          <WaveformTrack src={node.audioUrl} height={36} progress={0} />
        ) : (
          <div className="flex h-6 items-center justify-center gap-1.5 text-muted-foreground/60">
            <AudioLines className="size-3" />
            <span className="font-mono text-[9px] uppercase tracking-wider">
              No audio track
            </span>
          </div>
        )}
      </div>
    </NodeCard>
  );
}
