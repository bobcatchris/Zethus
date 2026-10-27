import { create } from "zustand";
import type { GuideMode } from "@/lib/conditioning";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * The conditioning rack's contents (owner msg-010, Z-051): the last frame and the control clip's sampled
 * frames. Kept in memory only - both are pictures of a file the user dropped in, and a stored data URL for 64
 * frames would fill the browser's quota. "+ New" clears them with the session.
 */
interface RackState {
  /** Last frame of the clip, as a data URL (the first frame lives in the composer's conditioning slot). */
  endUrl: string | null;
  /** Control/source clip, sampled into stills by the browser. */
  guideFrames: string[];
  guideMode: GuideMode;
  /** The clip's name, for the panel ("dance.mp4"). */
  guideName: string;
  /** True while the browser is sampling a clip. */
  sampling: boolean;
  setEnd: (url: string | null) => void;
  setGuide: (frames: string[], name: string) => void;
  setGuideMode: (mode: GuideMode) => void;
  setSampling: (on: boolean) => void;
  clear: () => void;
}

export const useRackStore = create<RackState>()((set) => ({
  endUrl: null,
  guideFrames: [],
  guideMode: "",
  guideName: "",
  sampling: false,
  setEnd: (endUrl) => set({ endUrl }),
  setGuide: (guideFrames, guideName) => set({ guideFrames, guideName }),
  setGuideMode: (guideMode) => set({ guideMode }),
  setSampling: (sampling) => set({ sampling }),
  clear: () => set({ endUrl: null, guideFrames: [], guideName: "", guideMode: "", sampling: false }),
}));
