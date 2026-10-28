/**
 * Curated style matrix (BOARD Z-032): one-tap aesthetic presets.
 *
 * A preset is prompt conditioning, not a mode: the chips add a short, fixed clause to the prompt the
 * engine receives and a small avoidance clause to the negative prompt. The user's own text is never
 * rewritten — `composeStyledPrompt` appends after it — and the deck keeps showing exactly what was
 * typed. The tokens are plain natural language, so every family handles them the same way, and they are
 * kept short so a style cannot drown the subject.
 */

export interface StylePreset {
  /** Stable id, used by the store and persisted under `zethus-composer`. */
  id: string;
  /** What the chip says. */
  label: string;
  /** One line under the chip / in its tooltip: what the style does. */
  hint: string;
  /** Appended to the positive prompt. */
  positive: string;
  /** Appended to the negative prompt (empty when the style needs no avoidance clause). */
  negative?: string;
}

export const STYLE_PRESETS: readonly StylePreset[] = [
  {
    id: "cinematic-35mm",
    label: "Cinematic 35mm",
    hint: "35mm film grain, an anamorphic lens flare and a cinematic colour grade",
    positive: "35mm film grain, anamorphic lens flare, cinematic color grade, shallow depth of field",
    negative: "digital video look, flat colors, oversharpened",
  },
  {
    id: "moody-noir",
    label: "Moody Noir",
    hint: "High-contrast chiaroscuro lighting with deep shadows",
    positive: "high contrast chiaroscuro lighting, deep shadows, moody noir atmosphere, dramatic key light",
    negative: "flat even lighting, washed out, low contrast",
  },
  {
    id: "hyperreal-macro",
    label: "Hyperreal Macro",
    hint: "Razor-sharp micro-texture and a shallow depth of field, read as 8K detail",
    positive: "8k resolution, razor sharp micro-texture, extreme detail, shallow depth of field",
    negative: "soft focus, blurry, low detail, compression artifacts",
  },
  {
    id: "vibrant-anime",
    label: "Vibrant Anime",
    hint: "Cel-shaded dynamic lighting with saturated hues",
    positive: "cel-shaded dynamic lighting, saturated hues, vibrant anime illustration, clean linework",
    negative: "photorealistic, desaturated, muddy colors",
  },
  {
    id: "ethereal-fantasy",
    label: "Ethereal Fantasy",
    hint: "Soft bloom, volumetric god rays and a mystical atmosphere",
    positive: "soft bloom, volumetric god rays, mystical ethereal atmosphere, glowing haze",
    negative: "harsh lighting, sterile, industrial",
  },
] as const;

const BY_ID = new Map(STYLE_PRESETS.map((preset) => [preset.id, preset]));

/** The presets named by `ids`, in matrix order, ignoring ids this build does not know. */
export function activeStyles(ids: readonly string[]): StylePreset[] {
  return STYLE_PRESETS.filter((preset) => ids.includes(preset.id));
}

/** Ids this build knows, de-duplicated and in matrix order. Anything else is dropped (a stored list
 *  survives a build that renames or removes a preset without breaking the deck). */
export function normalizeStyleIds(value: unknown): string[] {
  if (!Array.isArray(value)) return [];
  const wanted = new Set(value.filter((id): id is string => typeof id === "string"));
  return STYLE_PRESETS.filter((preset) => wanted.has(preset.id)).map((preset) => preset.id);
}

/** One chip pressed: on becomes off and off becomes on. */
export function toggleStyleId(ids: readonly string[], id: string): string[] {
  if (!BY_ID.has(id)) return normalizeStyleIds(ids);
  const next = ids.includes(id) ? ids.filter((item) => item !== id) : [...ids, id];
  return normalizeStyleIds(next);
}

/** The positive clause of the active presets, in matrix order; "" when none are active. */
export function stylePromptTokens(ids: readonly string[]): string {
  return activeStyles(ids)
    .map((preset) => preset.positive)
    .join(", ");
}

/** The negative clause of the active presets; "" when none are active. */
export function styleNegativeTokens(ids: readonly string[]): string {
  return activeStyles(ids)
    .map((preset) => preset.negative ?? "")
    .filter((text) => text.length > 0)
    .join(", ");
}

/** The prompt the engine receives: the user's words, then the active styles' clause. Never a rewrite. */
export function composeStyledPrompt(prompt: string, ids: readonly string[]): string {
  const base = prompt.trim();
  const extra = stylePromptTokens(ids);
  if (!extra) return base;
  return base ? `${base}, ${extra}` : extra;
}

/** The negative prompt the engine receives: the user's avoidances, then the active styles' clause. */
export function composeStyledNegative(negativePrompt: string, ids: readonly string[]): string {
  const base = negativePrompt.trim();
  const extra = styleNegativeTokens(ids);
  if (!extra) return base;
  return base ? `${base}, ${extra}` : extra;
}

/** What the matrix shows under the chips while something is on. */
export function describeActiveStyles(ids: readonly string[]): string {
  const active = activeStyles(ids);
  if (active.length === 0) return "";
  return active.map((preset) => preset.label).join(" + ");
}
