import { create } from "zustand";
import { persist } from "zustand/middleware";
import { DEFAULT_STILL_SCALE, isStillScale, type StillScale } from "@/lib/upscaleChoice";
import type { StudioPreset } from "@/lib/samplingChoice";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Studio generation defaults shared by the inspector's dispatch and the TopBar
 * settings popover. Persisted so the workspace reopens exactly as left.
 */
export const DEFAULT_NEGATIVE_PROMPT = "blurry, low quality, artifacts, watermark";

/**
 * The largest steps or guidance the gateway accepts (Z-324: it refuses above this with a list-shaped 422).
 *
 * The Studio's own controls never reach it - the sliders stop at 30 steps and 12 guidance - so this is a ceiling
 * for values that arrive from **storage**, not for anything the user just moved.
 */
export const SAMPLING_CEILING = 100;

/** A stored sampling value this build may send: a positive number within the ceiling, or null for "no choice". */
function storedSampling(value: unknown): number | null {
  if (typeof value !== "number" || !Number.isFinite(value) || value <= 0 || value > SAMPLING_CEILING) return null;
  return value;
}

interface SettingsState {
  /**
   * Steps for this run, or null for "the family's own recipe" (Z-184). The store holds a number only when the
   * user picked one: `samplingChoice.ts` sends 0 for null, which both the Python engine and the native core read
   * as "use the family's schedule". The old hardcoded 8 forced every family to 8 steps, so Wan 2.2's 16 and
   * Sulphur's 30 were unreachable from the Studio.
   */
  steps: number | null;
  /** Guidance scale, or null for the family's own (Wan 3.5, Sulphur 4.0, 1.0 elsewhere). */
  cfgScale: number | null;
  denoisingStrength: number;
  seed: number | null;
  seedLocked: boolean;
  teacacheEnabled: boolean;
  /** Z-642 Skip Steps: the first-block cache's strength, or null for Off. Sent only to a family that publishes one. */
  skipStepsStrength: number | null;
  /**
   * Ask the engine to reduce the bytes of the streamed blocks (Z-278, plan A.3 H-2). **Off by default and it must
   * stay that way**: the owner ruled the quality-for-speed trade in scope only as an opt-in (msg-109). The control
   * that set it is no longer offered (Argon msg-121 section 7: "the switch ships hidden until an engine reader
   * exists" - there is no reader in `backend/` or `native/`), so this key is now the wire contract only: the request
   * field is omitted entirely when it is false, which is what keeps the default payload byte-identical to the one
   * this Studio sent before the switch existed. The speed it would buy is unmeasured; the panel no longer quotes a
   * figure for it.
   */
  blockByteReduction: boolean;
  /**
   * The Studio mode this run asks for, or null for the family's base recipe (Z-187/D4). The gateway expands the
   * choice server-side, and what a recipe carries is the gateway's to say: wan22's is two adapters, four steps and
   * guidance 1.0, while `sulphur`'s and `h3_eros`'s are a step count and no adapters at all
   * (`studio_presets.FAMILY_PRESETS`, measured 2026-10-31). So the store keeps the *name* and never the numbers or
   * the mechanisms it implies: a recipe that changes upstream keeps up on its own, and no row here promises an
   * adapter a family's recipe does not carry.
   * The control is only shown for a family that publishes `fast`; `presetForRequest` refuses to send it elsewhere.
   */
  studioPreset: StudioPreset | null;
  /**
   * The sampler this run asks for, or null for the family's own (Z-380). The gateway accepts a name the family lists on
   * its **legacy** route only (`engine_bridge.FAMILY_SOLVERS`), so `samplingChoice.serializeSamplerPayload` sends it only
   * there: a core route runs its own sampler, and a leftover name from a legacy checkpoint never travels to it.
   */
  sampler: string | null;
  negativePrompt: string;
  /** Factor the Stage's Upscale button runs on a still (the last one picked from its menu). */
  upscaleScale: StillScale;
  setSteps: (steps: number | null) => void;
  setCfgScale: (cfg: number | null) => void;
  setDenoisingStrength: (strength: number) => void;
  setSeed: (seed: number | null) => void;
  setSeedLocked: (locked: boolean) => void;
  setTeacacheEnabled: (enabled: boolean) => void;
  setSkipStepsStrength: (strength: number | null) => void;
  setBlockByteReduction: (enabled: boolean) => void;
  setStudioPreset: (preset: StudioPreset | null) => void;
  setSampler: (sampler: string | null) => void;
  setNegativePrompt: (value: string) => void;
  setUpscaleScale: (scale: StillScale) => void;
}

export const useSettingsStore = create<SettingsState>()(
  persist(
    (set) => ({
      steps: null,
      cfgScale: null,
      denoisingStrength: 1.0,
      seed: null,
      seedLocked: false,
      teacacheEnabled: false,
      skipStepsStrength: null,
      blockByteReduction: false,
      studioPreset: null,
      sampler: null,
      negativePrompt: DEFAULT_NEGATIVE_PROMPT,
      upscaleScale: DEFAULT_STILL_SCALE,
      setSteps: (steps) => set({ steps }),
      setCfgScale: (cfgScale) => set({ cfgScale }),
      setDenoisingStrength: (denoisingStrength) => set({ denoisingStrength }),
      setSeed: (seed) => set({ seed }),
      setSeedLocked: (seedLocked) => set({ seedLocked }),
      setTeacacheEnabled: (teacacheEnabled) => set({ teacacheEnabled }),
      setSkipStepsStrength: (skipStepsStrength) => set({ skipStepsStrength }),
      setBlockByteReduction: (enabled) => set({ blockByteReduction: enabled }),
      setStudioPreset: (studioPreset) => set({ studioPreset }),
      setSampler: (sampler) => set({ sampler }),
      setNegativePrompt: (negativePrompt) => set({ negativePrompt }),
      setUpscaleScale: (upscaleScale) => set({ upscaleScale }),
    }),
    {
      name: "zethus-settings",
      // v2 (Z-184): steps and guidance became "null = the family's recipe". Every build before this one shipped
      // 8 steps and CFG 1 as the *only* default and wrote them to storage on the first render, so a stored 8 or 1
      // is the old default, not a decision - it maps to null. Any other stored number is a value the user moved
      // the slider to and survives as itself.
      version: 2,
      migrate: (persisted, version) => {
        const saved = (persisted ?? {}) as Partial<SettingsState>;
        if (version >= 2) return saved;
        return {
          ...saved,
          steps: saved.steps === 8 ? null : saved.steps,
          cfgScale: saved.cfgScale === 1 ? null : saved.cfgScale,
        };
      },
      // A stored factor this build does not offer (an edited or an older value) falls back to the default.
      merge: (stored, current) => {
        const saved = (stored ?? {}) as Partial<SettingsState>;
        return {
          ...current,
          ...saved,
          upscaleScale: isStillScale(saved.upscaleScale) ? saved.upscaleScale : current.upscaleScale,
          // Z-324: the gateway refuses steps or guidance above 100 with a list-shaped 422 (ZCode-1's amendment),
          // and no control here can produce one - the sliders stop at 30 steps and 12 guidance (TopBar 10), and a
          // family's own recipe travels as `0` = "use the family's" rather than as a number. What can produce one
          // is a **stored** value: an edited or foreign `zethus-settings`, or a number written by a build whose
          // slider went further. So the clamp sits at this load door and not in the request coercers, which must
          // keep sending what they are given - a 422 the gateway writes is more useful than a number the Studio
          // silently changed. Above the ceiling the value reads as "no choice", the family's recipe: the same rule
          // the unoffered preset and the withdrawn byte-reduction switch follow below.
          steps: storedSampling(saved.steps),
          cfgScale: storedSampling(saved.cfgScale),
          // a stored mode this build does not offer reads as "no choice", not as a mode to send
          studioPreset: saved.studioPreset === "fast" || saved.studioPreset === "quality" ? saved.studioPreset : null,
          // Z-380: a stored sampler is a word this build may send only if it is one: a non-string (an edited file) reads
          // as "no choice". Whether the *family* lists it is the gateway's check, and it answers 422 by name - which is
          // the honest refusal a stale name deserves, rather than a value silently swapped for the family's own.
          sampler:
            typeof saved.sampler === "string" && saved.sampler.trim() !== "" && saved.sampler.length <= 64
              ? saved.sampler.trim()
              : null,
          // Same rule for the byte-reduction option: this build offers no control for it (msg-121 section 7), so a
          // stored `true` is a leftover from the build that did - it reads as off rather than spending the trade on
          // every job from a switch the user can no longer see. Revert this line with the panel's block.
          blockByteReduction: false,
        };
      },
    }
  )
);
