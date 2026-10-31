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

/** The one number both routes read as "the family's own recipe". */
export const SAMPLING_UNSET = 0;

/** The steps a request carries: the user's own count, or 0 (= the family's recipe). */
export function stepsForRequest(steps: number | null | undefined): number {
  return typeof steps === "number" && Number.isFinite(steps) && steps > 0
    ? Math.round(steps)
    : SAMPLING_UNSET;
}

/**
 * The guidance a request carries. `fixed` is the value a native/hybrid route pins (routeLimits.coreFixedSampling:
 * 1.0, because the core has no classifier-free guidance); otherwise the user's own scale, or 0 = the family's.
 */
export function cfgForRequest(
  cfg: number | null | undefined,
  fixed: number | null | undefined = null
): number {
  if (typeof fixed === "number" && Number.isFinite(fixed)) return fixed;
  return typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0 ? cfg : SAMPLING_UNSET;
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
  fixed: number | null | undefined = null
): SamplingReadout {
  if (typeof fixed === "number" && Number.isFinite(fixed)) {
    return { auto: false, value: fixed, text: fixed.toFixed(1) };
  }
  if (typeof cfg === "number" && Number.isFinite(cfg) && cfg > 0) {
    return { auto: false, value: cfg, text: cfg.toFixed(1) };
  }
  return { auto: true, value: SAMPLING_UNSET, text: "auto" };
}
