import type { StateStorage } from "zustand/middleware";

/**
 * Browser storage for a store that changes many times a second (a rendering shot reports its step on every
 * telemetry packet). Writes are held back and only the latest value of each key is stored; the last one is
 * written when the page is hidden or closed, so a reload never loses it. A write the browser refuses (quota,
 * private mode) is dropped: the studio keeps working from memory.
 */
export function debouncedStorage(delayMs = 400): StateStorage {
  const pending = new Map<string, string>();
  let timer: ReturnType<typeof setTimeout> | undefined;

  const flush = () => {
    if (timer !== undefined) clearTimeout(timer);
    timer = undefined;
    for (const [name, value] of pending) {
      try {
        localStorage.setItem(name, value);
      } catch {
        /* quota or storage switched off */
      }
    }
    pending.clear();
  };

  if (typeof window !== "undefined" && typeof document !== "undefined") {
    window.addEventListener("pagehide", flush);
    window.addEventListener("beforeunload", flush);
    document.addEventListener("visibilitychange", () => {
      if (document.visibilityState === "hidden") flush();
    });
  }

  return {
    getItem: (name) => {
      const held = pending.get(name);
      if (held !== undefined) return held;
      try {
        return localStorage.getItem(name);
      } catch {
        return null;
      }
    },
    setItem: (name, value) => {
      pending.set(name, value);
      if (timer === undefined) timer = setTimeout(flush, delayMs);
    },
    removeItem: (name) => {
      pending.delete(name);
      try {
        localStorage.removeItem(name);
      } catch {
        /* nothing to remove */
      }
    },
  };
}
