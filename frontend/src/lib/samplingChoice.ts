/**
 * What the Studio sends for steps and guidance when it has no opinion of its own, and how it says so (Z-184).
 *
 * "No choice" is a real answer, and the wire already has one word for it on both routes: 0.
 *
 *   - the Python engine: `steps = int(job.get("steps") or spec["steps"])`
 *     (`backend/app/engine/engine_bridge.py:1676`), and
 *     `guide_scale_val = float(job.get("cfg")) if job.get("cfg") is not None and float(job.get("cfg")) > 0
 *      else defaults.get("guide_scale", 1.0)` (`:1770`)
 *   - the native core: `if (spec.steps != 0 && spec.steps != stage_1_steps && spec.steps != total_steps)`
 *     (`native/core/src/ipc_engine.cpp:471`), `spec.steps != 0 ? spec.steps : config_.default_steps` (`:783`),
 *     and the distilled families' own refusal sentence ends "0 takes them" (`:573`)
 *
 * So a Studio that sends 0 runs the family's recipe: Wan 2.2 at 16 steps and guidance 3.5, Sulphur at 30 and
 * 4.0, Eros and FL2VA at 20 - none of which the old hardcoded 8 steps / CFG 1 could reach, because the gateway
 * defaults are `steps: int = 8` and `cfg: float = 0.0` (`backend/app/main.py:165-168`) and every request carried
 * an explicit 8 and 1.
 *
 * The Studio therefore stores `null` for "no choice" and never a number it did not get from the user: a value
 * that happens to equal a family default is still a choice, and the engine's default is the one thing that keeps
 * up when a family's recipe changes.
 */

import { routeIsCore } from "@/lib/routeLimits";
import { parseStepCache, type StepCacheState } from "@/lib/stepCache";

/** The one number both routes read as "the family's own recipe". */
export const SAMPLING_UNSET = 0;

/**
 * The family's own recipe as `GET /api/v1/families` publishes it (Z-184/D5). `engine_bridge.family_catalog()`
 * carries a `defaults` block beside the step count: `cfg` is the family's `gen_defaults.guide_scale`, `solver`
 * and `shift` ride the same table and stay absent when the family has no such knob, and `attention` is the
 * family's own resolution (`config.attention_for`). Every field is nullable so a catalogue that predates the
 * block, or a family that names no knob, reads as "not published" rather than as a zero.
 */
export interface FamilyDefaults {
  steps: number | null;
  cfg: number | null;
  solver: string | null;
  shift: number | null;
  attention: string | null;
  /**
   * The family's step cache, as the same row publishes it under `features.step_cache` (Z-193/Z-201): "none"
   * everywhere today, because neither engine reads the flag. Not a sampling knob - it rides here because it
   * comes from the same `/api/v1/families` row and the Studio already holds that map.
   */
  stepCache: StepCacheState;
  /**
   * The step count Fast applies where the request carries none (`fast_steps` on the same row, from the gateway's own recipe table:
   * Wan 2.2 4, Sulphur 8, Eros 8), so the Steps row can print the number a Fast run really uses and not the base recipe's. Null where
   * the family has no Fast recipe, where the recipe leaves the count alone, and on a gateway that predates the field.
   */
  fastSteps: number | null;
  /**
   * The Studio's mode choices this family publishes (`presets` on the same row, Z-187/D4): "quality" always, and
   * "fast" only where the gateway defines a server-side recipe for the family. Empty on a gateway that predates
   * the field, which is why the mode control is hidden rather than shown with one choice.
   */
  presets: StudioPreset[];
  /**
   * The samplers this family's **legacy** pipeline can be asked for (`defaults.solvers` on the same row, Z-380).
   * Empty on a family with fewer than two (nothing to choose) and on every core route, where the sampler is the
   * core's own - so an empty list is the honest reason the control is not drawn, never a gap to fill in.
   */
  solvers: SolverChoice[];
}

/** One sampler a family's legacy pipeline runs, as `GET /api/v1/families` publishes it: the word the wire takes
 *  (`value`, `engine_bridge.FAMILY_SOLVERS`) and the Studio's label for it. */
export interface SolverChoice {
  value: string;
  label: string;
}

/** The two modes the gateway expands server-side (`studio_presets.presets_for`). */
export type StudioPreset = "quality" | "fast";

/**
 * One row of `GET /api/v1/families` -> the recipe it publishes, or null when it publishes no recipe at all.
 * `steps` is published twice (top level and inside `defaults`) and either answers; everything else lives in
 * `defaults` only. A non-positive or non-finite number is not a recipe value - the engine reads 0 as "unset"
 * on both routes, so a 0 in the catalogue would mean "no number", not "zero steps".
 */
export function parseFamilyDefaults(row: unknown): FamilyDefaults | null {
  if (!row || typeof row !== "object") return null;
  const top = row as Record<string, unknown>;
  const block = (top.defaults && typeof top.defaults === "object" ? top.defaults : {}) as Record<string, unknown>;
  const features = (top.features && typeof top.features === "object" ? top.features : {}) as Record<string, unknown>;
  const num = (v: unknown): number | null =>
    typeof v === "number" && Number.isFinite(v) && v > 0 ? v : null;
  const text = (v: unknown): string | null => (typeof v === "string" && v.trim() !== "" ? v : null);
  const steps = num(block.steps) ?? num(top.steps);
  // "quality" is the base recipe every family has; "fast" is published only where the gateway has one. A row that
  // names neither publishes no mode, and the control stays hidden (an older gateway, or a family with no recipe).
  const presets = Array.isArray(top.presets)
    ? [...new Set(
        (top.presets as unknown[])
          .filter((p): p is string => typeof p === "string")
          .map((p) => p.trim().toLowerCase())
          .filter((p): p is StudioPreset => p === "quality" || p === "fast")
      )]
    : [];
  // Z-380: the samplers the family lists, each a {value, label} row. A row without a usable `value` is not a name the
  // wire takes, so it is dropped rather than offered; a missing `label` reads as the value itself.
  const solvers: SolverChoice[] = Array.isArray(block.solvers)
    ? (block.solvers as unknown[]).flatMap((row) => {
        if (!row || typeof row !== "object") return [];
        const r = row as Record<string, unknown>;
        const value = text(r.value);
        if (value === null) return [];
        return [{ value, label: text(r.label) ?? value }];
      })
    : [];
  const defaults: FamilyDefaults = {
    steps: steps === null ? null : Math.round(steps),
    cfg: num(block.cfg),
    solver: text(block.solver),
    shift: num(block.shift),
    attention: text(block.attention),
    stepCache: parseStepCache(features.step_cache),
    presets,
    solvers,

    fastSteps: (() => {
      const fast = num(top.fast_steps);
      return fast === null ? null : Math.round(fast);
    })(),
  };
  // `attention` always answers, so it does not decide whether the row published a recipe; the four sampling
  // knobs do. A row that names none of them leaves the controls on a bare "auto" (the pre-Z-184 state).
  // `stepCache` is a capability, not a recipe, so it is deliberately not part of this test either: a family
  // that published a cache and no sampling knob would still leave the sliders on "auto", and the cache gate
  // reads "none" until the catalogue names a family that has one.
  const published =
    defaults.steps !== null || defaults.cfg !== null || defaults.solver !== null || defaults.shift !== null;
  return published ? defaults : null;
}

/**
 * The count a run takes when the Studio carries none of its own: the Fast recipe's when Fast is on and the family publishes one
 * (`fastSteps`), else the family's own. Null when the catalogue has not answered - the row then says "auto" and invents no number.
 */
export function recipeStepCount(
  familySteps: number | null | undefined,
  fastSteps: number | null | undefined,
  mode: StudioPreset | null | undefined
): number | null {
  if (mode === "fast" && typeof fastSteps === "number" && Number.isFinite(fastSteps) && fastSteps > 0) {
    return Math.round(fastSteps);
  }
  return typeof familySteps === "number" && Number.isFinite(familySteps) && familySteps > 0 ? Math.round(familySteps) : null;
}

/** The steps a request carries: the user's own count, or 0 (= the family's recipe). */
export function stepsForRequest(steps: number | null | undefined): number {
  return typeof steps === "number" && Number.isFinite(steps) && steps > 0
    ? Math.round(steps)
    : SAMPLING_UNSET;
}

/**
 * The guidance a request carries. `fixed` is a value the caller pins; the deck pins none since Z-665 (routeLimits.coreRefusedSampling:
 * 1.0, because the core has no classifier-free guidance); otherwise the user's own scale, or 0 = the family's.
 */
export function cfgForRequest(
  cfg: number | null | undefined,
  fixed: number | null | undefined = null
): number {
  if (typeof fixed === "number" && Number.isFinite(fixed)) return fixed;
  return typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0 ? cfg : SAMPLING_UNSET;
}

/**
 * The mode a request carries (Z-187/D4). `fast` only when the family publishes it: the store keeps the user's
 * choice across checkpoints, and a mode picked for Wan 2.2 must not follow the user to a family the gateway has no
 * recipe for - an unknown preset is refused at the door, so a stale "fast" would be a refused job rather than a
 * run. `null` is "no choice" (the family's base recipe), the same word the store uses for steps and guidance; the
 * gateway reads an absent preset as quality and never overrules a number the request already carries.
 */
export function presetForRequest(
  preset: string | null | undefined,
  defaults: FamilyDefaults | null | undefined
): StudioPreset | null {
  return preset === "fast" && defaults?.presets.includes("fast") === true ? "fast" : null;
}

export interface SamplingReadout {
  /** True when the run follows the family's recipe rather than a number the user picked. */
  auto: boolean;
  /** Where the slider sits. The family's own number when the catalogue publishes one. */
  value: number;
  /** What the control prints: "16 auto" when the family's count is known, "auto" when it is not. */
  text: string;
}

/**
 * What a steps control shows. `familySteps` is the count `GET /api/v1/families` publishes for the checkpoint's
 * family (`engine_bridge.family_catalog`, which already carries `steps`); null when the catalogue has not
 * answered, in which case the control still says "auto" rather than inventing a number.
 */
export function stepsReadout(
  steps: number | null | undefined,
  familySteps: number | null | undefined
): SamplingReadout {
  if (typeof steps === "number" && Number.isFinite(steps) && steps > 0) {
    const own = Math.round(steps);
    return { auto: false, value: own, text: `${own}` };
  }
  const known =
    typeof familySteps === "number" && Number.isFinite(familySteps) && familySteps > 0
      ? Math.round(familySteps)
      : null;
  return {
    auto: true,
    // the slider needs a position even when nothing is known; 8 is the gateway's own default, so the handle
    // sits where the run would land on the families whose recipe is 8 and nowhere misleading
    value: known ?? 8,
    text: known === null ? "auto" : `${known} auto`,
  };
}

/** What a guidance control shows. `fixed` is the core's pinned value on a native/hybrid route, else null. */
export function cfgReadout(
  cfg: number | null | undefined,
  fixed: number | null | undefined = null,
  familyCfg: number | null | undefined = null
): SamplingReadout {
  if (typeof fixed === "number" && Number.isFinite(fixed)) {
    return { auto: false, value: fixed, text: fixed.toFixed(1) };
  }
  if (typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0) {
    return { auto: false, value: cfg, text: cfg.toFixed(1) };
  }
  // The catalogue's own number (Z-184/D5), when it publishes one: Wan 2.2 runs 3.5, Sulphur 4.0, Krea2 raw 3.5,
  // Qwen base 4.0. Before the `defaults` block landed the row had nothing to print and said a bare "auto" on
  // every family, including the four whose guidance is not 1.0 - which is the gap this parameter closes.
  const known = typeof familyCfg === "number" && Number.isFinite(familyCfg) && familyCfg > 0 ? familyCfg : null;
  return {
    auto: true,
    // the slider sits on the family's own scale when it is known, so the handle is where the run lands
    value: known ?? SAMPLING_UNSET,
    text: known === null ? "auto" : `${known.toFixed(1)} auto`,
  };
}

export interface RecipeReadout {
  solver: string | null;
  shift: number | null;
  /** One line for the panel: "unipc, shift 5.0" / "unipc" / "shift 5.0", or null when neither is published. */
  text: string | null;
}

/**
 * The sampling recipe a "no opinion" run uses, as the *legacy* route passes it: `pipeline.generate(...,
 * shift=defaults["shift"], sample_solver=defaults["solver"], ...)` (`backend/app/engine/engine_bridge.py:1887`
 * for Wan 2.2, `:1916` for the H3 family) - the family's own figures, unconditionally, with no user override.
 *
 * `onCore` withholds the line on a native/hybrid checkpoint: there the sampling is the core's own pipeline and
 * the shift is the core's default (`native/core/src/ipc_engine.cpp:1413` substitutes `kDefaultVideoShift` when
 * the request carries none), so the catalogue's legacy figures would describe a route that is not running. The
 * same reason `cfgForRequest` pins 1.0 there - a figure the run does not use is worse than no figure.
 */
/**
 * Whether the Sampler control may be offered at all (Z-380): the legacy route hands the word to its pipeline as
 * `sample_solver`, while a native or hybrid route runs the core's own sampler and would drop it without a trace (the
 * gateway refuses such a job). A control that cannot change the picture is not drawn, and this is the one predicate the
 * deck and the request builder both read.
 */
export function canChooseSampler(route: Parameters<typeof routeIsCore>[0]): boolean {
  return !routeIsCore(route);
}

/**
 * The samplers to offer for a family on this route: the family's own list on the legacy route, and none on a core
 * route - where the sampler is the core's, so there is no list to show.
 */
export function solverChoicesFor(
  defaults: FamilyDefaults | null | undefined,
  route: Parameters<typeof routeIsCore>[0]
): SolverChoice[] {
  return routeIsCore(route) ? [] : defaults?.solvers ?? [];
}

/**
 * The wire field a sampler choice travels as (Z-380): `{ solver }` on a route that applies it, `{}` everywhere else.
 * "No choice" (`null`, `""`) sends nothing, so a job that names no sampler is byte-identical to the one this Studio
 * sent before the key existed - and a leftover choice from a legacy model can never reach a core route, which is the
 * honesty rule of Z-028 read at the last moment before the request leaves.
 */
export function serializeSamplerPayload(
  solver: string | null | undefined,
  route: Parameters<typeof routeIsCore>[0]
): { solver?: string } {
  if (routeIsCore(route)) return {};
  if (typeof solver !== "string") return {};
  const word = solver.trim();
  return word === "" || word === "auto" ? {} : { solver: word };
}

export function recipeReadout(
  defaults: FamilyDefaults | null | undefined,
  onCore: boolean
): RecipeReadout {
  if (onCore || !defaults) return { solver: null, shift: null, text: null };
  const { solver, shift } = defaults;
  const parts: string[] = [];
  if (solver) parts.push(solver);
  if (shift !== null) parts.push(`shift ${shift.toFixed(1)}`);
  return { solver, shift, text: parts.length > 0 ? parts.join(", ") : null };
}
