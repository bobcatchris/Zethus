import { useLayoutEffect, useRef, useState } from "react";

export interface FitBox {
  w: number;
  h: number;
}

/**
 * Largest w x h box with the given aspect that fits the measured container.
 * The returned ref goes on the container; the box sizes a child so media
 * never letterboxes and never distorts.
 */
export function useFit(aspect: number) {
  const ref = useRef<HTMLDivElement>(null);
  const [box, setBox] = useState<FitBox>({ w: 0, h: 0 });
  useLayoutEffect(() => {
    const el = ref.current;
    if (!el) return;
    const ro = new ResizeObserver(() => {
      const W = el.clientWidth;
      const H = el.clientHeight;
      const w = Math.min(W, H * aspect);
      setBox({ w, h: w / aspect });
    });
    ro.observe(el);
    return () => ro.disconnect();
  }, [aspect]);
  return { ref, box };
}
