import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import {
  addToReel,
  DEFAULT_EXPORT_FPS,
  moveInReel,
  normalizeExportFps,
  readReelClips,
  reelClipFromItem,
  removeFromReel,
  trimInReel,
  type ReelClip,
  type ReelFps,
} from "@/lib/reel";
import type { StudioItem } from "@/store/useStudioStore";

// Decline HMR so store edits reload cleanly instead of leaving the React tree subscribed to a stale instance.
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * The reel sequencer's state (BOARD Z-029): which shots are on the montage, in what order, and how each one is
 * trimmed. Persisted under `zethus-reel` — a montage is work in progress across a reload, the same way the
 * session is, and it is stored by shot id and file, so a reel reopens even before the catalogue is fetched.
 *
 * The tray itself (`components/timeline/ReelSequencer.tsx`) is a view of this; every rule that decides what a
 * reel *is* lives in `lib/reel.ts`, so the numbers the tray shows and the payload it exports come from the same
 * functions.
 */
interface ReelStoreState {
  clips: ReelClip[];
  /** The rate the reel is exported at (Z-033): 24, 30, or 60 with frame interpolation. */
  exportFps: ReelFps;
  setExportFps: (fps: number) => void;
  /** Put a shot on the end of the reel; a still, a shot with no file, a duplicate or a full reel does nothing. */
  addClip: (item: StudioItem) => boolean;
  removeClip: (clipId: string) => void;
  /** Move one entry one place left (-1) or right (+1). */
  moveClip: (clipId: string, direction: -1 | 1) => void;
  /** Trim one entry; both bounds are clamped to the clip (whole frames, at least one frame). */
  setTrim: (clipId: string, startFrame: number, endFrame: number) => void;
  clear: () => void;
}

/**
 * Storage for a context that has none: the probes load this module in Node, where `localStorage` is absent and
 * the persist middleware would warn on every write.
 */
const noStorage: StateStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

export const useReelStore = create<ReelStoreState>()(
  persist(
    (set, get) => ({
      clips: [],
      exportFps: DEFAULT_EXPORT_FPS,

      setExportFps: (fps) => set({ exportFps: normalizeExportFps(fps) }),

      addClip: (item) => {
        const before = get().clips;
        const clip = reelClipFromItem(item);
        if (clip === null) return false;
        const next = addToReel(before, clip);
        if (next.length === before.length) return false; // a duplicate, or the reel is full
        set({ clips: next });
        return true;
      },

      removeClip: (clipId) => set((state) => ({ clips: removeFromReel(state.clips, clipId) })),

      moveClip: (clipId, direction) =>
        set((state) => ({ clips: moveInReel(state.clips, clipId, direction) })),

      setTrim: (clipId, startFrame, endFrame) =>
        set((state) => ({ clips: trimInReel(state.clips, clipId, startFrame, endFrame) })),

      clear: () => set({ clips: [] }),
    }),
    {
      name: "zethus-reel",
      version: 1,
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? noStorage : window.localStorage
      ),
      partialize: (state) => ({ clips: state.clips, exportFps: state.exportFps }),
      // a stored entry this build cannot read is dropped rather than left to break the tray
      merge: (persisted, current) => {
        const stored = (persisted ?? {}) as { clips?: unknown; exportFps?: unknown };
        return {
          ...current,
          clips: readReelClips(stored.clips),
          exportFps: normalizeExportFps(stored.exportFps),
        };
      },
    }
  )
);
