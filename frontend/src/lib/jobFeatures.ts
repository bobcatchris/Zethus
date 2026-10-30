/**
 * What a still-image job reports about the optional features it was asked for (Prompt+, RGBA, a masked
 * repaint). The worker nests it in the terminal event's `result.features`. Pure helpers, shared by the
 * store, the stage and their probe.
 */

export interface JobFeatures {
  promptEnhancerApplied: boolean;
  rgbaApplied: boolean;
  /** The picture is a repaint of the painted area (it has the size of the picture that was painted over). */
  inpaintApplied: boolean;
  /** What Prompt+ wrote in place of the prompt, when it ran. */
  promptUsed: string | null;
  /** How long the rewrite took, in seconds, as the engine timed it. Null when the job did not say. */
  promptEnhancerSeconds: number | null;
  /** A request nothing honoured, or a language model that could not run, said in plain words. */
  notes: string[];
}

/** The wire object -> JobFeatures; null when the job reported none (clips, failed jobs). */
export function parseJobFeatures(raw: unknown): JobFeatures | null {
  if (typeof raw !== "object" || raw === null) return null;
  const wire = raw as Record<string, unknown>;
  const used = typeof wire.prompt_used === "string" ? wire.prompt_used.trim() : "";
  // The engine times the rewrite itself (`prompt_plus.rewrite` -> "seconds", stamped by
  // `engine_bridge.feature_outcome` only when Prompt+ really ran). A zero or a non-number is not a
  // measurement, so it reads as "the job did not say" rather than as an instant rewrite.
  const seconds = typeof wire.prompt_enhancer_seconds === "number" ? wire.prompt_enhancer_seconds : NaN;
  return {
    promptEnhancerApplied: wire.prompt_enhancer_applied === true,
    rgbaApplied: wire.rgba_applied === true,
    inpaintApplied: wire.inpaint_applied === true,
    promptUsed: used.length > 0 ? used : null,
    promptEnhancerSeconds: Number.isFinite(seconds) && seconds > 0 ? seconds : null,
    notes: Array.isArray(wire.notes)
      ? wire.notes.filter((n): n is string => typeof n === "string" && n.trim().length > 0)
      : [],
  };
}

/**
 * The stage chip for an item's notes: "Prompt+ skipped" when Prompt+ was asked for and did not write the
 * prompt, otherwise a plain "Note". Null when the job had nothing to say.
 */
export function noticeLabel(
  promptPlusRequested: boolean,
  promptUsed: string | undefined,
  notes: readonly string[] | undefined
): string | null {
  if (!notes || notes.length === 0) return null;
  return promptPlusRequested && !promptUsed ? "Prompt+ skipped" : "Note";
}
