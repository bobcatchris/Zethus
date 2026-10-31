// User presets (Z-166): a generation configuration saved by name, applied in one click, exported as JSON.
//
// What a preset is, and what it is not. It holds the choices that decide *what a run asks for*: the frame
// (aspect and still tier, or the H3 shape for video), the length, the look (style ids), the negative prompt,
// the sampling settings, and whether the seed is held. It does **not** hold the prompt: the prompt is the
// shot's content, and a preset that overwrote it would be a different feature - a template, not a preset.
// The conditioning still is not held either, for the same reason: it is a picture of this shot, not a setting.
//
// Why this module is pure. The store that keeps the list, the panel that draws it and `probe_user_presets.mjs`
// that judges it all read these functions, so "what a preset means" is stated once. The alternative - the
// normalization living in the panel and the export living in the store - is how the aspect label and the frame
// drifted apart in Z-163.
//
// Every value is normalized on the way in *and* on the way out of a file. A preset is data that can be edited
// by hand and shipped between machines, so a field that is missing, a string where a number belongs, or a
// number outside the control's own range is repaired rather than trusted - and a file that cannot be repaired
// is refused whole, with a reason, instead of half-applied.
import { CLIP_PRESET_SECONDS, normalizeClipSeconds } from "@/lib/clipLength";
import { normalizeStyleIds } from "@/lib/stylePresets";
import { CAMERA_MOTIONS, type CameraMotion } from "@/types/canvas";
import type { ResolutionTier } from "@/lib/imageShape";

/** Bumped when a field's meaning changes, so an old file can be refused rather than misread. */
export const PRESET_VERSION = 1;

/** The ranges the inspector's own controls use (CFG 0..12 step 0.5, denoise 0.05..1 step 0.05). */
export const CFG_RANGE = { min: 0, max: 12, step: 0.5 } as const;
export const DENOISE_RANGE = { min: 0.05, max: 1, step: 0.05 } as const;

/** One saved generation configuration. */
export interface PresetConfig {
  /** "auto" or an aspect label ("16:9"); on an H3 checkpoint the shape is the truth and this follows it. */
  aspect: string;
  /** Still quality tier: "auto" / "1k" / "1.5k" / "2k". */
  tier: ResolutionTier;
  /** Clip length asked for, in seconds (a preset from CLIP_PRESET_SECONDS). */
  clipSeconds: number;
  /** Active style ids, in matrix order (Z-032). */
  styleIds: string[];
  cameraMotion: CameraMotion;
  promptPlus: boolean;
  rgba: boolean;
  negativePrompt: string;
  /** Guidance scale, 0 for "the family's own" (Z-184: a saved 8 steps / CFG 1 used to be a value, not a choice). */
  cfgScale: number;
  denoisingStrength: number;
  /** True when the seed is held; the seed itself is not saved (a preset is a setup, not a roll). */
  seedLocked: boolean;
  /** The H3 frame preset id ("832x480"), or null when the run follows the aspect. */
  shape: string | null;
  /** The H3 frame count, or null when the run follows the length chip. */
  frames: number | null;
}

export interface UserPreset {
  id: string;
  name: string;
  /** ISO timestamp, for the list's order and for the file's own record. */
  savedAt: string;
  version: number;
  config: PresetConfig;
}

/** What the caller has on hand; every field is optional so a caller can pass what it owns. */
export type PresetInput = Partial<PresetConfig>;

const MAX_NAME = 60;

/** The still tiers this build ships (mirrors `RESOLUTION_TIERS` in imageShape.ts). */
const TIERS: readonly ResolutionTier[] = ["auto", "1k", "1.5k", "2k"];

function finite(value: unknown, fallback: number): number {
  const n = typeof value === "number" ? value : Number(value);
  return Number.isFinite(n) ? n : fallback;
}

function snap(value: number, range: { min: number; max: number; step: number }): number {
  const clamped = Math.min(range.max, Math.max(range.min, value));
  const steps = Math.round((clamped - range.min) / range.step);
  // two decimals, so 0.05 * 3 does not read as 0.15000000000000002 in a file a human edits
  return Number((range.min + steps * range.step).toFixed(4));
}

/** A string that is safe to put on the wire and in a file: trimmed, and never undefined. */
function text(value: unknown, fallback = ""): string {
  return typeof value === "string" ? value.trim() : fallback;
}

/**
 * A complete, legal configuration from whatever the caller has. Missing fields take the composer's own
 * defaults rather than zeroes, so a preset saved before a field existed does not silently mute it.
 */
export function captureConfig(input: PresetInput): PresetConfig {
  const motion = CAMERA_MOTIONS.includes(input.cameraMotion as CameraMotion)
    ? (input.cameraMotion as CameraMotion)
    : "static";
  // A hand-edited file may carry "73" where a number belongs; the policy is repair, not refuse.
  const rawFrames = finite(input.frames, Number.NaN);
  const frames = Number.isFinite(rawFrames) && rawFrames > 0 ? Math.round(rawFrames) : null;
  return {
    aspect: text(input.aspect, "16:9") || "16:9",
    tier: TIERS.includes(input.tier as ResolutionTier) ? (input.tier as ResolutionTier) : "auto",
    clipSeconds: normalizeClipSeconds(finite(input.clipSeconds, CLIP_PRESET_SECONDS[4])),
    styleIds: normalizeStyleIds(input.styleIds),
    cameraMotion: motion,
    promptPlus: input.promptPlus === true,
    rgba: input.rgba === true,
    negativePrompt: typeof input.negativePrompt === "string" ? input.negativePrompt : "",
    cfgScale: snap(finite(input.cfgScale, 1), CFG_RANGE),
    denoisingStrength: snap(finite(input.denoisingStrength, 1), DENOISE_RANGE),
    seedLocked: input.seedLocked === true,
    shape: text(input.shape) || null,
    frames,
  };
}

/** The name a preset is saved under: trimmed, single-spaced, and refused when there is nothing left. */
export function presetName(raw: unknown): string {
  const name = typeof raw === "string" ? raw.replace(/\s+/g, " ").trim() : "";
  if (name === "") throw new Error("A preset needs a name.");
  if (name.length > MAX_NAME) throw new Error(`A preset name is at most ${MAX_NAME} characters.`);
  return name;
}

/** True when two configurations ask for the same run (order-insensitive on the style list). */
export function sameConfig(a: PresetConfig, b: PresetConfig): boolean {
  const styles = (c: PresetConfig) => [...c.styleIds].sort().join(",");
  return (
    a.aspect === b.aspect &&
    a.tier === b.tier &&
    a.clipSeconds === b.clipSeconds &&
    styles(a) === styles(b) &&
    a.cameraMotion === b.cameraMotion &&
    a.promptPlus === b.promptPlus &&
    a.rgba === b.rgba &&
    a.negativePrompt === b.negativePrompt &&
    a.cfgScale === b.cfgScale &&
    a.denoisingStrength === b.denoisingStrength &&
    a.seedLocked === b.seedLocked &&
    a.shape === b.shape &&
    a.frames === b.frames
  );
}

/** A new preset. `id` and `now` are injected so the probe can be deterministic. */
export function makePreset(
  name: string,
  config: PresetConfig,
  id: string,
  now: string
): UserPreset {
  return { id, name: presetName(name), savedAt: now, version: PRESET_VERSION, config };
}

/** The file's shape: a version and the list, so an importer can tell what it is looking at. */
export interface PresetFile {
  version: number;
  presets: UserPreset[];
}

/** What an import did. Rejections carry the reason, so the panel can say why rather than "failed". */
export interface ImportResult {
  presets: UserPreset[];
  added: number;
  replaced: number;
  rejected: string[];
}

export function serializePresets(presets: readonly UserPreset[]): string {
  return `${JSON.stringify({ version: PRESET_VERSION, presets }, null, 2)}\n`;
}

function readPreset(raw: unknown): UserPreset | string {
  if (typeof raw !== "object" || raw === null) return "not an object";
  const row = raw as Record<string, unknown>;
  const id = text(row.id);
  if (id === "") return "no id";
  let name: string;
  try {
    name = presetName(row.name);
  } catch (error) {
    return error instanceof Error ? error.message : "bad name";
  }
  const version = finite(row.version, PRESET_VERSION);
  if (version > PRESET_VERSION) return `version ${version} is newer than this build (${PRESET_VERSION})`;
  const config = captureConfig((row.config ?? {}) as PresetInput);
  const savedAt = text(row.savedAt);
  return {
    id,
    name,
    savedAt: savedAt === "" ? new Date(0).toISOString() : savedAt,
    version: PRESET_VERSION,
    config,
  };
}

/**
 * Read a preset file. A file that is not JSON, or is JSON of the wrong shape, throws - there is nothing to
 * salvage and the caller must not act. A file that *is* a preset list keeps every entry it can repair and
 * reports the rest by index, so one hand-edited row cannot cost the user the other twenty.
 */
export function parsePresets(text_: string): ImportResult {
  let parsed: unknown;
  try {
    parsed = JSON.parse(text_);
  } catch {
    throw new Error("That file is not JSON.");
  }
  const rows = Array.isArray(parsed)
    ? parsed
    : typeof parsed === "object" && parsed !== null && Array.isArray((parsed as PresetFile).presets)
      ? (parsed as PresetFile).presets
      : null;
  if (rows === null) throw new Error("That file holds no preset list.");

  const presets: UserPreset[] = [];
  const rejected: string[] = [];
  rows.forEach((row, index) => {
    const read = readPreset(row);
    if (typeof read === "string") rejected.push(`#${index + 1}: ${read}`);
    else presets.push(read);
  });
  return { presets, added: presets.length, replaced: 0, rejected };
}

/**
 * Fold an import into the list already on disk. An id that is already there is replaced (the file is the
 * newer statement of that preset); a *name* that is already there under another id is added with a suffix,
 * because silently renaming the user's own preset is worse than a duplicate name.
 */
export function mergePresets(
  existing: readonly UserPreset[],
  incoming: readonly UserPreset[]
): ImportResult {
  const byId = new Map(existing.map((preset) => [preset.id, preset]));
  const names = new Set(existing.map((preset) => preset.name.toLowerCase()));
  let added = 0;
  let replaced = 0;
  for (const preset of incoming) {
    if (byId.has(preset.id)) {
      byId.set(preset.id, preset);
      replaced += 1;
      continue;
    }
    let name = preset.name;
    let n = 2;
    while (names.has(name.toLowerCase())) name = `${preset.name} (${n++})`;
    names.add(name.toLowerCase());
    byId.set(preset.id, { ...preset, name });
    added += 1;
  }
  return { presets: [...byId.values()], added, replaced, rejected: [] };
}

/** The order the list is drawn in: newest first, and stable when two share a timestamp. */
export function sortPresets(presets: readonly UserPreset[]): UserPreset[] {
  return [...presets].sort((a, b) => (a.savedAt === b.savedAt ? a.name.localeCompare(b.name) : a.savedAt < b.savedAt ? 1 : -1));
}

/**
 * The setters a preset is applied through, one per field. They are passed in rather than reached for, so the
 * panel can hand over the stores' own actions and `probe_user_presets.mjs` can hand over the *same* stores in
 * Node - "applying a preset" is then one function that is judged, not a block of calls inside a component that
 * only a browser can run.
 */
export interface PresetSinks {
  setAspect: (value: string) => void;
  setTier: (value: ResolutionTier) => void;
  setClipSeconds: (value: number) => void;
  setPromptPlus: (value: boolean) => void;
  setRgba: (value: boolean) => void;
  setStyles: (ids: string[]) => void;
  setCameraMotion: (value: CameraMotion) => void;
  setNegativePrompt: (value: string) => void;
  setCfgScale: (value: number | null) => void;
  setDenoisingStrength: (value: number) => void;
  setSeedLocked: (value: boolean) => void;
  setShape: (id: string | null) => void;
  setFrames: (frames: number | null) => void;
}

/**
 * Put a preset back. Every field goes through its own store action, so each store keeps its own normalization
 * (clip seconds, style ids, the tier list) - a preset cannot write a value the controls could not have produced.
 * The prompt is deliberately absent: it is the shot's content, not a setting.
 */
export function applyPreset(preset: UserPreset, sinks: PresetSinks): void {
  const c = preset.config;
  sinks.setAspect(c.aspect);
  sinks.setTier(c.tier);
  sinks.setClipSeconds(c.clipSeconds);
  sinks.setPromptPlus(c.promptPlus);
  sinks.setRgba(c.rgba);
  sinks.setStyles(c.styleIds);
  sinks.setCameraMotion(c.cameraMotion);
  sinks.setNegativePrompt(c.negativePrompt);
  // a saved 0 is "the family's own guidance", which the settings store holds as null (samplingChoice.ts)
  sinks.setCfgScale(c.cfgScale > 0 ? c.cfgScale : null);
  sinks.setDenoisingStrength(c.denoisingStrength);
  sinks.setSeedLocked(c.seedLocked);
  sinks.setShape(c.shape);
  sinks.setFrames(c.frames);
}

/** A file name a browser will accept, from the preset's own name. */
export function presetFileName(name: string): string {
  const stem = name.replace(/[^a-z0-9]+/gi, "-").replace(/^-+|-+$/g, "").toLowerCase();
  return `zethus-preset-${stem === "" ? "untitled" : stem}.json`;
}
