import { create } from "zustand";
import { persist } from "zustand/middleware";

// Store modules must never hot-swap in place: React Fast Refresh would keep
// the component tree on the old store instance while module-level side
// effects (hotkeys) bind to the new one. Decline HMR -> full clean reload.
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Cinema Zen Mode & panel layout persistence.
 * - `Tab` or `Z` slides every sidebar, drawer, and header offscreen and
 *   expands the Studio Canvas to 100% of the viewport (PRD §4.3).
 * - Per-panel fold/mute states persist to localStorage so the workspace
 *   reopens exactly as the user left it.
 */

export interface PanelState {
  isOpen: boolean;
  isVisible: boolean;
}

interface LayoutState {
  zenMode: boolean;
  toggleZenMode: () => void;
  setZenMode: (zen: boolean) => void;
  panelStates: Record<string, PanelState>;
  setPanelState: (id: string, isOpen: boolean, isVisible: boolean) => void;
}

export const useLayoutStore = create<LayoutState>()(
  persist(
    (set) => ({
      zenMode: false,
      toggleZenMode: () => set((state) => ({ zenMode: !state.zenMode })),
      setZenMode: (zen) => set({ zenMode: zen }),
      panelStates: {},
      setPanelState: (id, isOpen, isVisible) =>
        set((state) => ({
          panelStates: {
            ...state.panelStates,
            [id]: { isOpen, isVisible },
          },
        })),
    }),
    { name: "zethus-layout-storage" }
  )
);

// Global Cinema Zen Mode hotkeys (Tab / Z). Never hijack keystrokes while the
// user is typing in a field or holding modifier keys.
//
// HMR-safe by design: the listener is registered exactly once and reaches the
// store through a window-level indirection that each module version refreshes,
// so Vite hot-swaps never stack duplicate listeners bound to a stale store.
if (typeof window !== "undefined") {
  const w = window as Window & {
    __zethusToggleZen?: () => void;
    __zethusZenHotkeyBound?: boolean;
  };
  w.__zethusToggleZen = () => useLayoutStore.getState().toggleZenMode();
  if (!w.__zethusZenHotkeyBound) {
    w.__zethusZenHotkeyBound = true;
    window.addEventListener("keydown", (e) => {
      if (e.repeat || e.metaKey || e.ctrlKey || e.altKey) return;
      const target = e.target as HTMLElement | null;
      if (
        target?.tagName === "INPUT" ||
        target?.tagName === "TEXTAREA" ||
        target?.tagName === "SELECT" ||
        target?.isContentEditable
      ) {
        return;
      }
      if (e.key === "Tab" || e.key.toLowerCase() === "z") {
        e.preventDefault();
        w.__zethusToggleZen?.();
      }
    });
  }
}
