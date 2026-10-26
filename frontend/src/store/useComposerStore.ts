import { create } from "zustand";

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
}

export const useComposerStore = create<ComposerStoreState>()((set) => ({
  conditioning: null,
  setConditioning: (still) => set({ conditioning: still }),
}));
