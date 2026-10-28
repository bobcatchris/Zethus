import { useEffect, useMemo } from "react";
import { shellMode, type ShellMode } from "@/lib/shellLayout";
import { useLayoutStore } from "@/store/useLayoutStore";
import { useShellStore } from "@/store/useShellStore";

/** How the two side panels are shown right now (docked, a drawer, or hidden), for the window's width. */
export function useShellMode(): ShellMode {
  const width = useShellStore((s) => s.width);
  const sidebarOpen = useShellStore((s) => s.sidebarOpen);
  const inspectorOpen = useShellStore((s) => s.inspectorOpen);
  const drawer = useShellStore((s) => s.drawer);
  return useMemo(
    () => shellMode({ width, sidebarOpen, inspectorOpen, drawer }),
    [width, sidebarOpen, inspectorOpen, drawer]
  );
}

/**
 * The shell's window hooks, mounted once: the store learns the window's width (so the panels can dock or
 * collapse), Ctrl+B (Cmd+B) folds and unfolds the sidebar, and Escape closes an open drawer — or, when the
 * studio is in Cinema mode (Shift+Z, `useLayoutStore`), brings the panels back.
 */
export function useShellWindow(): void {
  useEffect(() => {
    let frame = 0;
    const measure = () => {
      frame = 0;
      useShellStore.getState().setWidth(window.innerWidth);
    };
    const onResize = () => {
      if (frame === 0) frame = window.requestAnimationFrame(measure);
    };
    measure();
    window.addEventListener("resize", onResize);
    window.addEventListener("orientationchange", onResize);
    return () => {
      if (frame !== 0) window.cancelAnimationFrame(frame);
      window.removeEventListener("resize", onResize);
      window.removeEventListener("orientationchange", onResize);
    };
  }, []);

  useEffect(() => {
    const onKey = (e: KeyboardEvent) => {
      if ((e.ctrlKey || e.metaKey) && !e.altKey && !e.shiftKey && e.key.toLowerCase() === "b") {
        // a modal dialog (the mask editor, a library) owns the keyboard while it is open; the panels stay put
        if (document.querySelector('[aria-modal="true"]') !== null) return;
        e.preventDefault();
        if (!e.repeat) useShellStore.getState().toggle("sidebar");
        return;
      }
      if (e.key === "Escape" && !e.defaultPrevented) {
        // Cinema mode first: it hides the panels, so there is no drawer left to close, and Escape is the way out
        const layout = useLayoutStore.getState();
        if (layout.zenMode) {
          layout.setZenMode(false);
          return;
        }
        useShellStore.getState().closeDrawer();
      }
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, []);
}
