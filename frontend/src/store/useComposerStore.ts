import { create } from "zustand";
import { persist } from "zustand/middleware";
import type { ResolutionTier } from "@/lib/imageShape";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Composer intent state.
 *
 * The conditioning slot holds the still the next "Animate to Video" run will
 * use as its start frame. The Stage's Animate action primes it; the Composer
 * renders the slot (thumbnail + camera motion pills + morphed primary CTA)
 * and consumes it on dispatch. `null` means the composer is in plain
 * Generate mode.
 *
 * The capsule's choices (aspect, quality tier, Prompt+, RGBA) persist, so
 * the workspace reopens exactly as it was left. The conditioning still does
 * not: it points at a session item that dies with the page.
 */
export interface ConditioningStill {
  /** Session item the still came from (recorded as the branch parent). */
  itemId: string;
  /** Rendered media (object/data/http URL) used as the start frame. */
  url: string;
  /** Inherited prompt, used when the composer well is empty. */
  prompt: string;
  /** Aspect label the branch inherits. */
  aspectRatio: string;
}

interface ComposerStoreState {
  conditioning: ConditioningStill | null;
  setConditioning: (still: ConditioningStill | null) => void;

  /** Aspect choice: "auto" (the prompt picks) or a label such as "16:9". */
  aspect: string;
  /** Still-image quality tier (Auto / 1K / 1.5K / 2K). */
  tier: ResolutionTier;
  /** Prompt+: rewrite the prompt before rendering (image models). */
  promptPlus: boolean;
  /** RGBA: keep the generated alpha channel (image models that support it). */
  rgba: boolean;

  setAspect: (aspect: string) => void;
  setTier: (tier: ResolutionTier) => void;
  setPromptPlus: (on: boolean) => void;
  setRgba: (on: boolean) => void;
}

export const useComposerStore = create<ComposerStoreState>()(
  persist(
    (set) => ({
      conditioning: null,
      setConditioning: (still) => set({ conditioning: still }),

      aspect: "16:9",
      tier: "auto",
      promptPlus: false,
      rgba: false,

      setAspect: (aspect) => set({ aspect }),
      setTier: (tier) => set({ tier }),
      setPromptPlus: (promptPlus) => set({ promptPlus }),
      setRgba: (rgba) => set({ rgba }),
    }),
    {
      name: "zethus-composer",
      version: 1,
      partialize: (state) => ({
        aspect: state.aspect,
        tier: state.tier,
        promptPlus: state.promptPlus,
        rgba: state.rgba,
      }),
    }
  )
);
