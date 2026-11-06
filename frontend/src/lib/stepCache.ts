/**
 * The Skip Steps selector (Z-642): the Studio's half of the first-block step cache.
 *
 * The engine side is `_apply_step_cache` in `backend/app/engine/engine_bridge.py` and the gate `check_step_cache` in
 * `backend/app/main.py`. The catalogue (`GET /api/v1/families`, `engine_bridge.family_catalog`) publishes
 * `features.step_cache` per family: `"first_block"` on 10Eros (`h3_eros`, the only family the cache is wired to), and
 * `"none"` everywhere else. A request carries `step_cache: "first_block"` and `step_cache_strength` only for a family
 * that publishes it and only when the user chose a strength; every other request carries neither, and the gateway's
 * default is `"none"`.
 *
 * The older `teacache` flag is not a capability any engine reads (Z-193/Z-201): it is sent as `false`, always.
 *
 * Unknown or absent catalogue words read as `"none"`: a value this build does not know is not a promise.
 */

/** The catalogue's words for a family's step cache. */
export type StepCacheState = "none" | "first_block";

/** The strengths the gateway accepts (`STEP_CACHE_STRENGTHS` in backend/app/main.py). Nothing else is ever sent. */
export const SKIP_STEPS_STRENGTHS: readonly number[] = [0.06, 0.08, 0.1, 0.12, 0.14];

/** What the selector means when a family is chosen but the user has not picked a strength: the gateway's own default. */
export const SKIP_STEPS_DEFAULT_STRENGTH = 0.08;

/**
 * The catalogue's word for one family, read through: exactly `first_block` is a cache, anything else is `none`.
 */
export function parseStepCache(value: unknown): StepCacheState {
  return value === "first_block" ? "first_block" : "none";
}

export interface StepCacheControl {
  /** True when at least one family in the catalogue publishes a cache, so the selector has something to select for. */
  offered: boolean;
  /** What the panel says in the selector's place; null while the selector is offered. */
  note: string | null;
}

/** Said where the selector would be. Short enough for the 288 px popover content box (w-80 minus p-4). */
export const STEP_CACHE_ABSENT_NOTE =
  "No family publishes a step cache — the engine carries the flag and applies nothing.";

/**
 * The panel's decision for the catalogue as a whole, because the selector is one persisted value sent on every job.
 * A single family publishing a cache is enough to offer it.
 */
export function stepCacheControl(states: readonly (StepCacheState | undefined)[]): StepCacheControl {
  const offered = states.some((state) => state === "first_block");
  return { offered, note: offered ? null : STEP_CACHE_ABSENT_NOTE };
}

/**
 * The Skip Steps fields one job's request carries. Empty unless the family publishes a cache AND the user chose a
 * listed strength: a family without a cache gets nothing, whatever the selector says (including a value left in
 * storage). A chosen value the gateway does not list is not sent either.
 */
export function skipStepsFields(
  strength: number | null | undefined,
  state: StepCacheState | undefined,
): { step_cache?: "first_block"; step_cache_strength?: number } {
  if (state !== "first_block") return {};
  if (strength === null || strength === undefined) return {};
  const listed = SKIP_STEPS_STRENGTHS.some((s) => Math.abs(s - strength) < 1e-9);
  if (!listed) return {};
  return { step_cache: "first_block", step_cache_strength: strength };
}

/** One family's state out of the catalogue map, or undefined when the catalogue has not answered. */
export function stepCacheStateFor(
  byFamily: Record<string, { stepCache?: StepCacheState } | null | undefined> | undefined,
  family: string | null | undefined
): StepCacheState | undefined {
  if (!family || !byFamily) return undefined;
  return byFamily[family]?.stepCache;
}
