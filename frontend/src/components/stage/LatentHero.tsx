import { useEffect, useRef, useState } from "react";
import { Activity } from "lucide-react";
import { useZethusStore, type LatentFrame } from "@/store/useZethusStore";
import { cn } from "@/lib/utils";

/** Backend paces the relay at 10 fps; never draw faster than this. */
const MIN_FRAME_INTERVAL_MS = 100;

interface LatentHeroProps {
  className?: string;
  /** Start-frame poster (source still conditioning) shown until live frames land. */
  posterUrl?: string;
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

/**
 * Hero latent surface: renders the live 10 fps binary preview relayed on the
 * shared socket. Frames are drawn via store.subscribe + direct `ctx.drawImage`
 * with object-contain framing — the React render path is never touched while
 * a stream is live (the only post-mount setState fires once, on the first
 * frame). A poster still shows underneath until real frames arrive.
 */
export function LatentHero({ className, posterUrl }: LatentHeroProps) {
  const canvasRef = useRef<HTMLCanvasElement>(null);
  const posterRef = useRef<HTMLImageElement>(null);
  const connection = useZethusStore((s) => s.connection);
  const [hasFrame, setHasFrame] = useState(false);

  const sizeRef = useRef({ w: 0, h: 0, dpr: 1 });
  const bitmapRef = useRef<DecodedFrame | null>(null);
  const engine = useRef({
    latest: null as LatentFrame | null,
    seenVersion: -1,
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

    const iw = img.width;
    const ih = img.height;
    if (!iw || !ih) return;
    // Object-contain: the latent fits the hero box without distortion.
    const scale = Math.min(w / iw, h / ih);
    const dw = iw * scale;
    const dh = ih * scale;
    ctx.imageSmoothingEnabled = true;
    ctx.imageSmoothingQuality = "high";
    ctx.drawImage(img, (w - dw) / 2, (h - dh) / 2, dw, dh);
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

    const onStoreChange = () => {
      const store = useZethusStore.getState();
      if (store.frameVersion === s.seenVersion) return;
      s.seenVersion = store.frameVersion;
      s.latest = store.latentFrame;
      scheduleDraw();
    };

    // A frame may already be parked before this component mounts.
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

  const statusText =
    connection === "connecting"
      ? "Connecting to engine..."
      : connection === "open"
        ? "Awaiting latent preview stream"
        : "Engine offline — preview idle";

  return (
    <div className={cn("relative h-full w-full", className)}>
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

      {!hasFrame && !posterUrl && (
        <div className="absolute inset-0 flex flex-col items-center justify-center gap-2">
          <Activity className="h-5 w-5 animate-pulse-subtle text-primary/70" />
          <p className="font-mono text-[11px] text-muted-foreground">{statusText}</p>
          <p className="font-mono text-[10px] text-muted-foreground/60">
            10 fps latent relay · WebP/JPEG
          </p>
        </div>
      )}
    </div>
  );
}
