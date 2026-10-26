import { create } from "zustand";
import { persist } from "zustand/middleware";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Studio generation defaults shared by the Composer dispatch and the TopBar
 * settings popover. Persisted so the workspace reopens exactly as left.
 */
export const DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, artifacts, watermark";

interface SettingsState {
  steps: number;
  cfgScale: number;
  teacacheEnabled: boolean;
  negativePrompt: string;
  setSteps: (steps: number) => void;
  setCfgScale: (cfg: number) => void;
  setTeacacheEnabled: (enabled: boolean) => void;
  setNegativePrompt: (value: string) => void;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      steps: 8,
      cfgScale: 1,
      teacacheEnabled: false,
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      setSteps: (steps) => set({ steps }),
      setCfgScale: (cfgScale) => set({ cfgScale }),
      setTeacacheEnabled: (teacacheEnabled) => set({ teacacheEnabled }),
      setNegativePrompt: (negativePrompt) => set({ negativePrompt }),
    }),
    { name: "zethus-settings" }
  )
);
