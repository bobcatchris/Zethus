import { create } from "zustand";
import { persist } from "zustand/middleware";
import { modalOwnsKeyboard } from "@/lib/modalGuard";

// Store modules must never hot-swap in place: React Fast Refresh would keep
// the component tree on the old store instance while module-level side
// effects (hotkeys) bind to the new one. Decline HMR -> full clean reload.
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Cinema Zen Mode & panel layout persistence.
 * - `Shift+Z` slides every sidebar, drawer, and header offscreen and expands the Studio Canvas to 100% of the
 *   viewport (PRD §4.3).
 * - Per-panel fold/mute states persist to localStorage so the workspace reopens exactly as the user left it.
 *
 * The hotkey is deliberately not a bare key. It used to be `Tab` *or* `Z`, and swallowing `Tab` took keyboard
 * focus away from everything outside a text field: no way to reach a button, a chip or the timeline with the
 * keyboard, which is the one thing Tab is for. `Z` alone was no better — it is a letter people type. Shift+Z
 * is a deliberate chord, and the field guard below keeps it out of anything being typed into (Z-037).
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
    {
      name: "zethus-layout-storage",
      // Only the per-panel states are a preference. Cinema mode is a view the user steps into and out of, not a
      // thing to reopen into: a reload that came back with every panel hidden and no way to tell why would be a
      // trap (and a `zenMode` saved before Shift+Z was wired would do exactly that).
      partialize: (state) => ({ panelStates: state.panelStates }),
    }
  )
);

// Global Cinema Zen Mode hotkey (Shift+Z). Never hijack keystrokes while the
// user is typing in a field, holding a modifier other than Shift, or while an
// overlay owns the keyboard (Z-122: the mask editor, All Media, a library - the
// dialog is what the user is looking at, and the panels behind it must stay put).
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
      // Shift+Z only: Tab belongs to the browser's focus order, and a bare Z belongs to the user's typing.
      if (e.shiftKey && e.key.toLowerCase() === "z") {
        // the same rule the shell's own chords use (lib/useShell.ts re-exports it)
        if (modalOwnsKeyboard()) return;
        e.preventDefault();
        w.__zethusToggleZen?.();
      }
    });
  }
}
