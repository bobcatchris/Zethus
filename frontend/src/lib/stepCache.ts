/**
 * Whether the Studio may offer an inference cache at all (Z-201).
 *
 * The control exists (the TopBar popover's "Inference Cache"), the setting persists, and the wire carries it:
 * `teacache: bool` on `GenerateRequest` (`backend/app/main.py:173`), forwarded to the core as field tag 12 "B"
 * (`backend/app/engine/ipc/messages.py:81`). What no route does is apply it.
 *
 *   - The core decodes tag 12 into `bool teacache{false}` (`native/core/src/ipc_messages.cpp:199` writes it,
 *     `:235` reads it back) and no other file under `native/core/src/` names the field, so the value stops at
 *     the decoder.
 *   - The legacy worker never reads `job["teacache"]` (`engine_bridge.py`, the note beside
 *     `features.step_cache`), which is why the catalogue publishes the capability rather than assuming it.
 *   - `family_catalog()` therefore publishes `features.step_cache: "none"` for all 15 families (Z-193).
 *
 * A switch offered on every family that changes nothing on any of them is the same defect class as the
 * attention notes (Z-152/Z-156/Z-158) and the LoRA refusal (Z-179): the panel promising a capability the
 * engine does not have. So the control is data-driven - it appears only when the catalogue names a family that
 * publishes a cache, and a request only carries the flag for that family.
 *
 * The value is read from `GET /api/v1/families` (`engine_bridge.family_catalog`), not from `ModelInfo.features`:
 * that block is `/api/v1/models`' own vocabulary (`"prompt_enhancer" | "rgba" | "inpaint"`) and does not carry
 * this field. Adding it there would have typed a field the models endpoint never sends.
 */

/** The catalogue's word for a family's step cache. */
export type StepCacheState = "none" | "native";

/**
 * One family's published state. Anything that is not the catalogue's "native" reads as "none": an unpublished,
 * misspelled or future value is not a promise, and the conservative direction here is to withhold the control.
 */
export function parseStepCache(value: unknown): StepCacheState {
  return value === "native" ? "native" : "none";
}

export interface StepCacheControl {
  /** True when at least one family in the catalogue publishes a cache, so the switch has something to switch. */
  offered: boolean;
  /** What the panel says in the switch's place; null while the switch is offered. */
  note: string | null;
}

/** Said where the switch would be. Short enough for the 288 px popover content box (w-80 minus p-4). */
export const STEP_CACHE_ABSENT_NOTE =
  "No family publishes a step cache — the engine carries the flag and applies nothing.";

/**
 * The panel's decision for the catalogue as a whole, because the setting is global: it is one persisted value
 * sent on every job, not a per-model control. A single family publishing a cache is enough to offer it.
 */
export function stepCacheControl(states: readonly (StepCacheState | undefined)[]): StepCacheControl {
  const offered = states.some((state) => state === "native");
  return { offered, note: offered ? null : STEP_CACHE_ABSENT_NOTE };
}

/**
 * Whether one job's request carries the flag. The switch is the user's opinion; the family is the engine's
 * answer, and a family that publishes no cache gets `false` whatever the switch says - including a value left
 * in storage from before this gate existed.
 */
export function teacacheForRequest(enabled: boolean, state: StepCacheState | undefined): boolean {
  return enabled === true && state === "native";
}

/** One family's state out of the catalogue map, or undefined when the catalogue has not answered. */
export function stepCacheStateFor(
  byFamily: Record<string, { stepCache?: StepCacheState } | null | undefined> | undefined,
  family: string | null | undefined
): StepCacheState | undefined {
  if (!family || !byFamily) return undefined;
  return byFamily[family]?.stepCache;
}
