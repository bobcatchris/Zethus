import { create } from "zustand";
import { createJSONStorage, persist, type StateStorage } from "zustand/middleware";
import { DEFAULT_CLIP_SECONDS, normalizeClipSeconds } from "@/lib/clipLength";
import type { ResolutionTier } from "@/lib/imageShape";
import { isPromptPlusThinking, type PromptPlusThinking } from "@/lib/promptPlusThinking";
import { normalizeStyleIds, toggleStyleId } from "@/lib/stylePresets";
import { CAMERA_MOTIONS, type CameraMotion } from "@/types/canvas";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Intent state of the prompt: what the inspector deck is asked to run.
 *
 * The conditioning slot holds the still the next "Animate to Video" run will
 * use as its start frame. The Stage's Animate action primes it; the inspector
 * renders the slot (thumbnail + camera motion pills + morphed primary CTA)
 * and consumes it on dispatch. `null` means the deck is in plain
 * Generate mode.
 *
 * The deck's choices (aspect, quality tier, clip length, Prompt+, RGBA) persist, so
 * the workspace reopens exactly as it was left. The conditioning still does
 * not: it points at a session item that dies with the page. Neither does the
 * prompt text (a draft): it lives here, not in the field, so a new session can
 * clear it from outside.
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

  /** The prompt as typed (a draft: not kept across a page load). */
  prompt: string;
  setPrompt: (prompt: string) => void;

  /** Aspect choice: "auto" (the prompt picks) or a label such as "16:9". */
  aspect: string;
  /** Still-image quality tier (Auto / 1K / 1.5K / 2K). */
  tier: ResolutionTier;
  /**
   * Clip length asked for, in seconds (one of `CLIP_PRESET_SECONDS`). Each checkpoint turns it into
   * the frame count nearest on its own grid (video models), so the chip and the request agree.
   */
  clipSeconds: number;
  /** Prompt+: rewrite the prompt before rendering (image models). */
  promptPlus: boolean;
  /**
   * The reasoning allowance a Prompt+ rewrite is given (handoff Section 5): the family's own, none, or a brief pass. Persisted
   * like the toggle beside it; it is a preference about how the rewrite is written, not part of a preset.
   */
  promptPlusThinking: PromptPlusThinking;
  /** RGBA: keep the generated alpha channel (image models that support it). */
  rgba: boolean;
  /**
   * Active style presets (Z-032), in matrix order. They are persisted, like aspect and tier: a chosen
   * look is a preference, and the chips show it again after a reload. Dispatch composes them onto the
   * request; the prompt field holds the typed text only.
   */
  styleIds: string[];
  /**
   * The Director's camera move (Z-028) for the next animated still. Persisted with the rest: it is a choice
   * about the shot being set up, and losing it on a reload was the reason it used to be a local `useState`.
   * "static" is a real choice (a still that holds), not "no choice".
   */
  cameraMotion: CameraMotion;

  setAspect: (aspect: string) => void;
  setTier: (tier: ResolutionTier) => void;
  setClipSeconds: (seconds: number) => void;
  setPromptPlus: (on: boolean) => void;
  setPromptPlusThinking: (choice: PromptPlusThinking) => void;
  setRgba: (on: boolean) => void;
  /** Press one style chip: on -> off, off -> on. */
  toggleStyle: (id: string) => void;
  /**
   * Set the whole active list (Z-166). A saved preset carries a *set* of styles, not a sequence of presses, and
   * replaying `toggleStyle` for each id would toggle off any style the current setup already had on.
   */
  setStyles: (ids: string[]) => void;
  /** The "None" chip: clear every active preset. */
  clearStyles: () => void;
  setCameraMotion: (motion: CameraMotion) => void;
}

/**
 * Storage for a context that has none: this module is also loaded in Node by the probes, where `localStorage`
 * does not exist. Without a stand-in the persist middleware warns on every write and the probe output reads
 * like a failure (Z-032, `tools/ops/probe_style_matrix.mjs`).
 */
const noStorage: StateStorage = {
  getItem: () => null,
  setItem: () => undefined,
  removeItem: () => undefined,
};

export const useComposerStore = create<ComposerStoreState>()(
  persist(
    (set) => ({
      conditioning: null,
      setConditioning: (still) => set({ conditioning: still }),

      prompt: "",
      setPrompt: (prompt) => set({ prompt }),

      aspect: "16:9",
      tier: "auto",
      clipSeconds: DEFAULT_CLIP_SECONDS,
      promptPlus: false,
      promptPlusThinking: "default" as PromptPlusThinking,
      rgba: false,
      styleIds: [],
      cameraMotion: "static" as CameraMotion,

      setAspect: (aspect) => set({ aspect }),
      setTier: (tier) => set({ tier }),
      // The chips own the offered lengths now that each family has its own envelope (FastH3 7.2 s, LTX 30 s),
      // so a value is clamped rather than snapped onto the shared 1..5 s list; `clipChoice` resolves it against
      // the family's grid at dispatch.
      setClipSeconds: (clipSeconds) => set({ clipSeconds: normalizeClipSeconds(clipSeconds) }),
      setPromptPlus: (promptPlus) => set({ promptPlus }),
      setPromptPlusThinking: (promptPlusThinking) => set({ promptPlusThinking }),
      setRgba: (rgba) => set({ rgba }),
      toggleStyle: (id) => set((state) => ({ styleIds: toggleStyleId(state.styleIds, id) })),
      setStyles: (ids) => set({ styleIds: normalizeStyleIds(ids) }),
      clearStyles: () => set({ styleIds: [] }),
      setCameraMotion: (cameraMotion) =>
        set({ cameraMotion: CAMERA_MOTIONS.includes(cameraMotion) ? cameraMotion : "static" }),
    }),
    {
      name: "zethus-composer",
      // v2: the length became seconds (`clipSeconds`); a v1 copy's `clipFrames` is dropped, and the
      // merge below puts the default duration back when the stored one is not a preset.
      version: 2,
      storage: createJSONStorage(() =>
        typeof window === "undefined" ? noStorage : window.localStorage
      ),
      partialize: (state) => ({
        aspect: state.aspect,
        tier: state.tier,
        clipSeconds: state.clipSeconds,
        promptPlus: state.promptPlus,
        promptPlusThinking: state.promptPlusThinking,
        rgba: state.rgba,
        styleIds: state.styleIds,
        cameraMotion: state.cameraMotion,
      }),
      merge: (persisted, current) => {
        const stored = (persisted ?? {}) as Partial<ComposerStoreState>;
        return {
          ...current,
          ...stored,
          clipSeconds: normalizeClipSeconds(
            typeof stored.clipSeconds === "number" ? stored.clipSeconds : DEFAULT_CLIP_SECONDS
          ),
          // a stored choice this build does not know (or none: a copy from before the control) is the family's own
          promptPlusThinking: isPromptPlusThinking(stored.promptPlusThinking) ? stored.promptPlusThinking : "default",
          // a stored preset this build no longer ships is dropped rather than left dangling
          styleIds: normalizeStyleIds(stored.styleIds),
          // a stored move this build no longer ships falls back to the still that holds
          cameraMotion: CAMERA_MOTIONS.includes(stored.cameraMotion as CameraMotion)
            ? (stored.cameraMotion as CameraMotion)
            : "static",
        };
      },
    }
  )
);
