import { create } from "zustand";
import { persist } from "zustand/middleware";
import { DEFAULT_STILL_SCALE, isStillScale, type StillScale } from "@/lib/upscaleChoice";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Studio generation defaults shared by the inspector's dispatch and the TopBar
 * settings popover. Persisted so the workspace reopens exactly as left.
 */
export const DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, artifacts, watermark";

interface SettingsState {
  steps: number;
  cfgScale: number;
  denoisingStrength: number;
  seed: number | null;
  seedLocked: boolean;
  teacacheEnabled: boolean;
  negativePrompt: string;
  /** Factor the Stage's Upscale button runs on a still (the last one picked from its menu). */
  upscaleScale: StillScale;
  setSteps: (steps: number) => void;
  setCfgScale: (cfg: number) => void;
  setDenoisingStrength: (strength: number) => void;
  setSeed: (seed: number | null) => void;
  setSeedLocked: (locked: boolean) => void;
  setTeacacheEnabled: (enabled: boolean) => void;
  setNegativePrompt: (value: string) => void;
  setUpscaleScale: (scale: StillScale) => void;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      steps: 8,
      cfgScale: 1,
      denoisingStrength: 1.0,
      seed: null,
      seedLocked: false,
      teacacheEnabled: false,
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      upscaleScale: DEFAULT_STILL_SCALE,
      setSteps: (steps) => set({ steps }),
      setCfgScale: (cfgScale) => set({ cfgScale }),
      setDenoisingStrength: (denoisingStrength) => set({ denoisingStrength }),
      setSeed: (seed) => set({ seed }),
      setSeedLocked: (seedLocked) => set({ seedLocked }),
      setTeacacheEnabled: (teacacheEnabled) => set({ teacacheEnabled }),
      setNegativePrompt: (negativePrompt) => set({ negativePrompt }),
      setUpscaleScale: (upscaleScale) => set({ upscaleScale }),
    }),
    {
      name: "zethus-settings",
      // A stored factor this build does not offer (an edited or an older value) falls back to the default.
      merge: (stored, current) => {
        const saved = (stored ?? {}) as Partial<SettingsState>;
        return {
          ...current,
          ...saved,
          upscaleScale: isStillScale(saved.upscaleScale) ? saved.upscaleScale : current.upscaleScale,
        };
      },
    }
  )
);
