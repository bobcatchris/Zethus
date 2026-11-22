// The seed field's own parse (Z-844, NW-5): what a typed seed becomes, and when the typed value was
// outside the range a seed runs in - 0 to 2^31 - 1 - so the field can SAY it clamped instead of
// rewriting the number in silence ("entered -5, field reads 0", the QA finding).
export const SEED_MAX = 2147483647;

/** The parse of one edit of the seed field: the value it becomes, and the value it clamped from. */
export interface SeedParse {
  /** The seed the edit produces; null when the field was cleared (a random seed). */
  value: number | null;
  /** The typed value when it sat outside 0..SEED_MAX and was clamped; null when nothing was clamped. */
  clampedFrom: number | null;
}

export function parseSeedInput(raw: string): SeedParse {
  if (raw === "") return { value: null, clampedFrom: null };
  const typed = Number.parseInt(raw, 10);
  if (!Number.isFinite(typed)) return { value: 0, clampedFrom: null };
  if (typed < 0) return { value: 0, clampedFrom: typed };
  if (typed > SEED_MAX) return { value: SEED_MAX, clampedFrom: typed };
  return { value: typed, clampedFrom: null };
}

/** The sentence the seed row shows for a clamped edit, or null when nothing was clamped. */
export function seedClampSentence(clampedFrom: number | null): string | null {
  if (clampedFrom === null) return null;
  const to = clampedFrom < 0 ? 0 : SEED_MAX;
  const shown = clampedFrom.toLocaleString("en-US");
  const becomes = to.toLocaleString("en-US");
  return `Seeds run 0 to ${SEED_MAX.toLocaleString("en-US")}: ${shown} was clamped to ${becomes}.`;
}
