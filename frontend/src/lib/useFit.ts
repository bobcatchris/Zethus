import { useCallback, useLayoutEffect, useState } from "react";

export interface FitBox {
  w: number;
  h: number;
}

/** The measured size of the container the box was fitted into, in CSS px. */
export interface FitViewport {
  width: number;
  height: number;
}

/**
 * Largest w x h box with the given aspect that fits the measured container.
 * The returned ref goes on the container; the box sizes a child so media
 * never letterboxes and never distorts. `viewport` is the container's own size
 * and `el` the container element itself (null while none carries the ref), for
 * the zoom that works inside it.
 *
 * The ref is a callback ref held in state, so the observer follows whichever
 * element currently carries it. The stage swaps its frame element in and out
 * (empty, rendering, done) while the aspect stays the same; a plain RefObject
 * would keep watching the node that mounted first, or nothing at all, and the
 * box would stay 0x0 (media then renders at its natural size and spills out of
 * the stage).
 */
export function useFit(aspect: number) {
  const [el, setEl] = useState<HTMLDivElement | null>(null);
  const ref = useCallback((node: HTMLDivElement | null) => setEl(node), []);
  const [box, setBox] = useState<FitBox>({ w: 0, h: 0 });
  const [viewport, setViewport] = useState<FitViewport>({ width: 0, height: 0 });

  useLayoutEffect(() => {
    if (!el) return;
    const measure = () => {
      const W = el.clientWidth;
      const H = el.clientHeight;
      const w = Math.min(W, H * aspect);
      setBox((prev) =>
        prev.w === w && prev.h === w / aspect ? prev : { w, h: w / aspect }
      );
      setViewport((prev) => (prev.width === W && prev.height === H ? prev : { width: W, height: H }));
    };
    // size before the first paint; the observer only reports later changes
    measure();
    const ro = new ResizeObserver(measure);
    ro.observe(el);
    return () => ro.disconnect();
  }, [el, aspect]);

  return { ref, box, viewport, el };
}
