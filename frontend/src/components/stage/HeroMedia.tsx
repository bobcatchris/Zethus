import {
  useEffect,
  useLayoutEffect,
  useRef,
  useState,
  type AnimationEvent,
  type RefObject,
} from "react";
import type { StudioItem } from "@/store/useStudioStore";

/** A result that has not decoded after this long is shown anyway, so a stall never leaves the box empty. */
const DECODE_GIVE_UP_MS = 4000;

/** The hatch lasts under a second; if it has not reported back by now (tab hidden, animation cancelled) it is over. */
const HATCH_GIVE_UP_MS = 2500;

type Phase = "wait" | "hatch" | "shown";

interface HeroMediaProps {
  item: StudioItem;
  /**
   * A result that has just finished rendering. It is held back (invisible) until it is decoded,
   * then hatches open over the preview underneath: a soft aperture grows from the centre while
   * the picture sharpens out of a blur. Anything else (switching items, reloading a session)
   * appears at once.
   */
  reveal: boolean;
  /** Called once the reveal has played out, so the preview underneath can be released. */
  onRevealed: () => void;
  videoRef: RefObject<HTMLVideoElement | null>;
  /** A still reports its own pixel size once it is loaded (the zoom's one-to-one needs it). */
  onMeasured?: (size: { width: number; height: number }) => void;
}

function prefersReducedMotion(): boolean {
  return (
    typeof window !== "undefined" &&
    typeof window.matchMedia === "function" &&
    window.matchMedia("(prefers-reduced-motion: reduce)").matches
  );
}

/** The finished still or clip on the stage, with the hatch reveal for a fresh result. */
export function HeroMedia({ item, reveal, onRevealed, videoRef, onMeasured }: HeroMediaProps) {
  const [phase, setPhase] = useState<Phase>(reveal ? "wait" : "shown");
  // Mirrors `phase` so the handlers below (fired by the browser, possibly twice) act on the latest value.
  const phaseRef = useRef<Phase>(phase);
  const imgRef = useRef<HTMLImageElement>(null);
  const revealedRef = useRef(onRevealed);
  revealedRef.current = onRevealed;
  const measuredRef = useRef(onMeasured);
  measuredRef.current = onMeasured;

  const go = (next: Phase) => {
    phaseRef.current = next;
    setPhase(next);
  };

  const finish = () => {
    if (phaseRef.current === "shown") return;
    go("shown");
    revealedRef.current();
  };

  /** Decoded: let the aperture open. Reduced motion skips the show and just hands over. */
  const ready = () => {
    if (phaseRef.current !== "wait") return;
    if (prefersReducedMotion()) {
      finish();
      return;
    }
    go("hatch");
  };

  // A cached still never fires `load` after mount: check it up front.
  useLayoutEffect(() => {
    const img = imgRef.current;
    if (img && img.complete && img.naturalWidth > 0) {
      measuredRef.current?.({ width: img.naturalWidth, height: img.naturalHeight });
    }
    if (phaseRef.current === "wait" && img && img.complete && img.naturalWidth > 0) {
      void img.decode().catch(() => undefined).then(ready);
    }
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, []);

  useEffect(() => {
    if (phase === "shown") return;
    const timer = window.setTimeout(
      phase === "wait" ? ready : finish,
      phase === "wait" ? DECODE_GIVE_UP_MS : HATCH_GIVE_UP_MS
    );
    return () => window.clearTimeout(timer);
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [phase]);

  const className = [
    "stage-img",
    phase === "wait" ? "hatch-wait" : phase === "hatch" ? "hatch-in" : "",
  ]
    .filter(Boolean)
    .join(" ");

  const [muted, setMuted] = useState(false);

  const onAnimationEnd = (event: AnimationEvent) => {
    if (event.target === event.currentTarget && phaseRef.current === "hatch") finish();
  };

  const handleVideoLoadedData = (event: React.SyntheticEvent<HTMLVideoElement>) => {
    ready();
    const vid = event.currentTarget;
    vid.play().catch(() => {
      setMuted(true);
      void vid.play().catch(() => undefined);
    });
  };

  if (item.type === "video") {
    return (
      <video
        ref={videoRef}
        controls
        autoPlay
        loop
        muted={muted}
        playsInline
        preload="metadata"
        poster={item.thumbnailUrl || undefined}
        src={item.url}
        className={className}
        onLoadedData={handleVideoLoadedData}
        onError={finish}
        onAnimationEnd={onAnimationEnd}
      />
    );
  }

  return (
    <img
      ref={imgRef}
      src={item.url}
      alt={item.prompt || "Generated still"}
      draggable={false}
      className={className}
      onLoad={(event) => {
        const img = event.currentTarget;
        measuredRef.current?.({ width: img.naturalWidth, height: img.naturalHeight });
        void img.decode().catch(() => undefined).then(ready);
      }}
      onError={finish}
      onAnimationEnd={onAnimationEnd}
    />
  );
}
