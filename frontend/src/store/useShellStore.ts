import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { debouncedStorage } from "@/lib/debouncedStorage";
import {
  FALLBACK_WIDTH,
  canDock,
  drawerAfterResize,
  nextDrawer,
  toggleKind,
  type Panel,
} from "@/lib/shellLayout";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * The shell's two side panels: the sidebar (projects, All Media, hardware) and the inspector (prompt, model,
 * format, generate). What the user chose for the docked panels is kept in the browser (`zethus-shell`); the
 * drawer that is open on a narrow window, the width itself and the All Media window are not. `lib/shellLayout.ts`
 * holds the rules that turn these into what is on screen.
 */
interface ShellState {
  /** The user's choice for the docked sidebar (a window of 1200 px or more). */
  sidebarOpen: boolean;
  /** The user's choice for the docked inspector (a window of 900 px or more). */
  inspectorOpen: boolean;
  /** The panel open as a drawer over the stage, on a window too narrow to dock it. */
  drawer: Panel | null;
  /** Window width in CSS pixels, kept up to date by the shell. */
  width: number;
  /** The All Media window is open. */
  galleryOpen: boolean;

  setWidth: (width: number) => void;
  /** The panel's toggle button: collapse or expand it when it docks, open or close its drawer when it does not. */
  toggle: (panel: Panel) => void;
  /** Show the panel whichever way the window allows. */
  open: (panel: Panel) => void;
  /** Hide the panel whichever way it is shown. */
  close: (panel: Panel) => void;
  closeDrawer: () => void;
  setGalleryOpen: (open: boolean) => void;
}

function initialWidth(): number {
  return typeof window !== "undefined" && window.innerWidth > 0 ? window.innerWidth : FALLBACK_WIDTH;
}

const choiceKey = (panel: Panel) => (panel === "sidebar" ? "sidebarOpen" : "inspectorOpen");

export const useShellStore = create<ShellState>()(
  persist(
    (set, get) => ({
      sidebarOpen: true,
      inspectorOpen: true,
      drawer: null,
      width: initialWidth(),
      galleryOpen: false,

      setWidth: (width) => {
        if (!Number.isFinite(width) || width <= 0 || width === get().width) return;
        set({ width, drawer: drawerAfterResize(get().drawer, width) });
      },

      toggle: (panel) => {
        const { width, drawer } = get();
        if (toggleKind(panel, width) === "dock") {
          const key = choiceKey(panel);
          set({ [key]: !get()[key] } as Partial<ShellState>);
        } else {
          set({ drawer: nextDrawer(drawer, panel) });
        }
      },

      open: (panel) => {
        if (canDock(panel, get().width)) set({ [choiceKey(panel)]: true } as Partial<ShellState>);
        else set({ drawer: panel });
      },

      close: (panel) => {
        if (canDock(panel, get().width)) set({ [choiceKey(panel)]: false } as Partial<ShellState>);
        else if (get().drawer === panel) set({ drawer: null });
      },

      closeDrawer: () => {
        if (get().drawer !== null) set({ drawer: null });
      },

      setGalleryOpen: (open) => set({ galleryOpen: open }),
    }),
    {
      name: "zethus-shell",
      version: 1,
      storage: createJSONStorage(() => debouncedStorage(150)),
      partialize: (state) => ({ sidebarOpen: state.sidebarOpen, inspectorOpen: state.inspectorOpen }),
      merge: (persisted, current) => {
        const saved = (persisted ?? {}) as Partial<Pick<ShellState, "sidebarOpen" | "inspectorOpen">>;
        return {
          ...current,
          sidebarOpen: typeof saved.sidebarOpen === "boolean" ? saved.sidebarOpen : current.sidebarOpen,
          inspectorOpen: typeof saved.inspectorOpen === "boolean" ? saved.inspectorOpen : current.inspectorOpen,
        };
      },
    }
  )
);
