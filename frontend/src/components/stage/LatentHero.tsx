import { useEffect, useRef, useState } from "react";
import { Activity } from "lucide-react";
import { getActiveJobLink } from "@/lib/gateway";
import { crc32 } from "@/lib/crc32";
import { developBlur, developSaturation, developScale } from "@/lib/develop";
import { useZethusStore, type LatentFrame } from "@/store/useZethusStore";
import { cn } from "@/lib/utils";

/** Backend paces the relay at 10 fps; never draw faster than this. */
const MIN_FRAME_INTERVAL_MS = 100;

/** Sharpening is eased across this span, so the 10 fps frames melt into each other between steps. */
const DEVELOP_EASE_MS = 900;

/** Box size assumed for the blur until the canvas has been measured (the first paint is already soft). */
const UNMEASURED_SIDE = 320;

interface LatentHeroProps {
  className?: string;
  /** Start-frame poster (source still conditioning) shown until live frames land. */
  posterUrl?: string;
  /** How far the render has come (0..1): the preview sharpens and warms up as it grows. */
  progress?: number;
  /** No caption: the result is already landing, only the quiet sheen holds the box. */
  quiet?: boolean;
}

type DecodedFrame = ImageBitmap | HTMLImageElement;

async function decodeBlob(blob: Blob): Promise<DecodedFrame | null> {
  if (typeof createImageBitmap === "function") {
    try {
      return await createImageBitmap(blob);
    } catch {
      // Malformed bitmap promise — fall through to the <img> path.
    }
  }
  const url = URL.createObjectURL(blob);
  try {
    const img = new Image();
    img.decoding = "async";
    await new Promise<void>((resolve, reject) => {
      img.onload = () => resolve();
      img.onerror = () => reject(new Error("latent frame decode failed"));
      img.src = url;
    });
    return img;
  } catch {
    return null;
  } finally {
    URL.revokeObjectURL(url);
  }
}

function disposeFrame(frame: DecodedFrame | null): void {
  if (frame && "close" in frame) frame.close();
}

function captionFor(connection: string, phase: string | undefined): string {
  if (connection === "connecting") return "Connecting to engine...";
  if (connection !== "open") return "Engine offline — preview idle";
  if (phase === "loading") return "Loading model...";
  if (phase === "enhancing") return "Writing the prompt...";
  if (phase === "encoding") return "Encoding the prompt...";
  if (phase === "decoding_vae") return "Decoding...";
  if (phase === "audio_decode") return "Decoding the audio...";
  if (phase === "exporting") return "Writing the file...";
  if (phase === "finalising") return "Finishing...";
  return "Awaiting latent preview stream";
}

/**
 * Hero latent surface: renders the live 10 fps binary preview relayed on the
 * shared socket. Frames are drawn via store.subscribe + direct `ctx.drawImage`
 * — the React render path is never touched while a stream is live (the only
 * post-mount setState fires once, on the first frame). It fills its parent
 * box: the engine squashes every preview to a square, so stretching it to the
 * box of the real shot undoes the squash and leaves no bars.
 *
 * Before the first frame a poster still (or a quiet sheen) holds the box, so
 * the stage never sits empty. While frames arrive the canvas develops: blur
 * and washed colour ease off with `progress` (see `lib/develop`).
 *
 * Only frames of the running job are shown. A frame parked by an earlier job
 * is ignored unless it carries the running job's id, so a new render never
 * opens on the last picture of the previous one.
 */
export function LatentHero({ className, posterUrl, progress = 0, quiet = false }: LatentHeroProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const posterRef = useRef<HTMLImageElement>(null);
  const connection = useZethusStore((s) => s.connection);
  const phase = useZethusStore((s) => s.telemetry?.status);
  const [hasFrame, setHasFrame] = useState(false);
  const [shortSide, setShortSide] = useState(0);
  const [reducedMotion] = useState(
    () =>
      typeof window !== "undefined" &&
      typeof window.matchMedia === "function" &&
      window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );

  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });
  const bitmapRef = useRef<DecodedFrame | null>(null);
  const engine = useRef({
    latest: null as LatentFrame | null,
    seenVersion: -1,
    /** Frames at or below this version were parked before this surface mounted. */
    baseline: 0,
    lastDrawAt: 0,
    timer: null as ReturnType<typeof setTimeout> | null,
    decoding: false,
    disposed: false,
    drewFirstFrame: false,
  });

  const drawDecoded = (img: DecodedFrame) => {
    const canvas = canvasRef.current;
    const ctx = canvas?.getContext("2d");
    if (!canvas || !ctx) return;
    const { w, h, dpr } = sizeRef.current;
    if (w === 0 || h === 0) return;

    ctx.setTransform(dpr, 0, 0, dpr, 0, 0);
    ctx.clearRect(0, 0, w, h);

    if (!img.width || !img.height) return;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, 0, 0, w, h);
  };

  const scheduleDraw = () => {
    const s = engine.current;
    if (s.disposed || s.decoding || s.timer !== null) return;
    const wait = Math.max(0, s.lastDrawAt + MIN_FRAME_INTERVAL_MS - performance.now());
    s.timer = setTimeout(() => {
      s.timer = null;
      void runDraw();
    }, wait);
  };

  const runDraw = async () => {
    const s = engine.current;
    const frame = s.latest;
    if (s.disposed || s.decoding || !frame) return;
    s.decoding = true;
    let decoded: DecodedFrame | null = null;
    try {
      decoded = await decodeBlob(frame.blob);
    } catch {
      decoded = null;
    }
    s.decoding = false;
    if (s.disposed) {
      disposeFrame(decoded);
      return;
    }
    // A newer frame landed while decoding — drop this one and drain the newest.
    if (frame !== s.latest) {
      disposeFrame(decoded);
      scheduleDraw();
      return;
    }
    if (!decoded) return;
    disposeFrame(bitmapRef.current);
    bitmapRef.current = decoded;
    s.lastDrawAt = performance.now();
    drawDecoded(decoded);
    if (posterRef.current) posterRef.current.style.opacity = "0";
    if (!s.drewFirstFrame) {
      s.drewFirstFrame = true;
      setHasFrame(true);
    }
  };

  // Keep the canvas backing store matched to the element box (DPR-aware).
  useEffect(() => {
    const canvas = canvasRef.current;
    if (!canvas) return;
    const ro = new ResizeObserver((entries) => {
      const rect = entries[0]?.contentRect;
      if (!rect || rect.width === 0 || rect.height === 0) return;
      const dpr = Math.min(window.devicePixelRatio || 1, 2);
      sizeRef.current = { w: rect.width, h: rect.height, dpr };
      canvas.width = Math.round(rect.width * dpr);
      canvas.height = Math.round(rect.height * dpr);
      setShortSide(Math.min(rect.width, rect.height));
      if (bitmapRef.current) drawDecoded(bitmapRef.current);
    });
    ro.observe(canvas);
    return () => ro.disconnect();
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // Frame intake: subscribe outside the React render path.
  useEffect(() => {
    const s = engine.current;
    s.disposed = false;
    s.baseline = useZethusStore.getState().frameVersion;

    const onStoreChange = () => {
      const store = useZethusStore.getState();
      if (store.frameVersion === s.seenVersion) return;
      s.seenVersion = store.frameVersion;
      const frame = store.latentFrame;
      if (!frame) return;
      if (store.frameVersion <= s.baseline) {
        // Parked before this surface mounted: only the running job's own frame belongs here.
        const link = getActiveJobLink();
        if (link === null || frame.jobIdHash !== crc32(link.jobId)) return;
      }
      s.latest = frame;
      scheduleDraw();
    };

    // The running job's frame may already be parked before this component mounts.
    onStoreChange();

    const unsubscribe = useZethusStore.subscribe(onStoreChange);
    return () => {
      unsubscribe();
      s.disposed = true;
      if (s.timer !== null) clearTimeout(s.timer);
      s.timer = null;
      disposeFrame(bitmapRef.current);
      bitmapRef.current = null;
    };
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  // The develop look: soft and washed at step zero, sharp and full-colour at the last step.
  // The first picture appears already at its starting softness (no transition until a frame is
  // up), then every step eases the next value in.
  const side = shortSide > 0 ? shortSide : UNMEASURED_SIDE;
  const blur = reducedMotion ? 0 : developBlur(progress, side);
  const developStyle = reducedMotion
    ? undefined
    : {
        filter: `blur(${blur.toFixed(2)}px) saturate(${developSaturation(progress).toFixed(3)})`,
        transform: `scale(${developScale(blur, side).toFixed(4)})`,
        transition: hasFrame
          ? `filter ${DEVELOP_EASE_MS}ms linear, transform ${DEVELOP_EASE_MS}ms linear`
          : "none",
      };

  return (
    <div className={cn("latent-surface", className)} data-has-frame={hasFrame || undefined}>
      {posterUrl && (
        <img
          ref={posterRef}
          src={posterUrl}
          alt=""
          draggable={false}
          className="pointer-events-none absolute inset-0 h-full w-full object-cover transition-opacity duration-300"
        />
      )}
      <canvas ref={canvasRef} className="absolute inset-0 h-full w-full" style={developStyle} />

      {!hasFrame && !posterUrl && (
        <div className="latent-wait">
          {!quiet && (
            <>
              <Activity className="h-5 w-5 animate-pulse-subtle text-primary/70" />
              <p className="font-mono text-[11px] text-muted-foreground">
                {captionFor(connection, phase)}
              </p>
              <p className="font-mono text-[10px] text-muted-foreground/60">
                10 fps latent relay · WebP/JPEG
              </p>
            </>
          )}
        </div>
      )}
    </div>
  );
}
