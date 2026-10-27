// Aspect and resolution math for the inspector (pure functions, no React).
//
// Still-image models take an explicit pixel shape. The inspector offers an
// aspect chip row (with an "Auto" chip) and a quality tier (Auto / 1K / 1.5K /
// 2K); this module turns the pair into the exact "WxH" the gateway receives.
//
// * A tier is a pixel budget: the side of the square holding the same number
//   of pixels (1K = 1024 x 1024 = 1.05 MP). The aspect then reshapes that
//   budget, so 16:9 at 1K is 1376 x 768 rather than a 1024-wide strip.
// * Every side snaps to a multiple of 32, the grid the image pipelines use.
// * Any "W:H" label is understood, so stills minted at 3:2 still animate and
//   upscale with the right video shape downstream.

/** Aspect choice that lets the prompt pick the shape. */
export const AUTO_ASPECT = "auto";

export type ResolutionTier = "auto" | "1k" | "1.5k" | "2k";

export interface TierDef {
  id: ResolutionTier;
  label: string;
  /** Side of the square that holds the tier's pixel budget. */
  edge: number;
  title: string;
}

export const RESOLUTION_TIERS: readonly TierDef[] = [
  { id: "auto", label: "Auto", edge: 1024, title: "Model-native size (about 1 megapixel)" },
  { id: "1k", label: "1K", edge: 1024, title: "About 1 megapixel (1024x1024 when square)" },
  { id: "1.5k", label: "1.5K", edge: 1536, title: "About 2.4 megapixels (1536x1536 when square)" },
  { id: "2k", label: "2K", edge: 2048, title: "About 4.2 megapixels (2048x2048 when square)" },
];

export interface AspectDef {
  label: string;
  /** Proportional width/height (not pixels): drives the chip wireframe. */
  width: number;
  height: number;
  description: string;
}

/** Aspect chips offered for still-image models. */
export const IMAGE_ASPECTS: readonly AspectDef[] = [
  { label: "1:1", width: 1, height: 1, description: "Square" },
  { label: "16:9", width: 16, height: 9, description: "Landscape" },
  { label: "9:16", width: 9, height: 16, description: "Tall phone frame" },
  { label: "4:3", width: 4, height: 3, description: "Classic" },
  { label: "3:4", width: 3, height: 4, description: "Portrait" },
  { label: "3:2", width: 3, height: 2, description: "Photo landscape" },
  { label: "2:3", width: 2, height: 3, description: "Photo portrait" },
  { label: "2.39:1", width: 2.39, height: 1, description: "Anamorphic scope" },
];

/** Hard bounds for any side (px); the image pipelines top out at 4096 squared. */
const MIN_SIDE = 256;
const MAX_SIDE = 4096;
const SNAP = 32;

/** Pixel count of the video frame budget (832 x 480), for non-preset video shapes. */
const VIDEO_AREA = 832 * 480;
const VIDEO_MIN_SIDE = 128;

/** "16:9" / "2.39:1" -> 1.777... ; null when the label is not a W:H pair. */
export function ratioOfLabel(label: string): number | null {
  const match = /^(\d+(?:\.\d+)?):(\d+(?:\.\d+)?)$/.exec(label.trim());
  if (!match) return null;
  const w = Number.parseFloat(match[1]);
  const h = Number.parseFloat(match[2]);
  return w > 0 && h > 0 ? w / h : null;
}

function snap(value: number, min: number, max: number): number {
  return Math.min(max, Math.max(min, Math.round(value / SNAP) * SNAP));
}

/** Pixel shape holding `edge * edge` pixels at the given width / height ratio. */
function shapeForBudget(ratio: number, area: number, min: number, max: number) {
  const height = Math.sqrt(area / ratio);
  return { width: snap(height * ratio, min, max), height: snap(height, min, max) };
}

/** Still-image pixel shape for an aspect ratio at a quality tier. */
export function imageShape(ratio: number, tier: ResolutionTier): { width: number; height: number } {
  const edge = (RESOLUTION_TIERS.find((t) => t.id === tier) ?? RESOLUTION_TIERS[0]).edge;
  return shapeForBudget(ratio, edge * edge, MIN_SIDE, MAX_SIDE);
}

/**
 * Scale a pixel shape by `factor`, keeping its proportions and holding the
 * longest side within `limit` (an upscale never distorts a capped shape).
 */
export function scaleShape(
  shape: { width: number; height: number },
  factor: number,
  limit: number
): { width: number; height: number } {
  const k = Math.min(factor, limit / Math.max(shape.width, shape.height));
  return {
    width: snap(shape.width * k, SNAP, MAX_SIDE),
    height: snap(shape.height * k, SNAP, MAX_SIDE),
  };
}

/** Video pixel shape for a ratio outside the fixed preset table. */
export function videoShape(ratio: number): { width: number; height: number } {
  return shapeForBudget(ratio, VIDEO_AREA, VIDEO_MIN_SIDE, MAX_SIDE);
}

/**
 * Aspect for the "Auto" chip, read from the prompt: an explicit ratio wins
 * ("16:9"), then words that imply a shape (logo -> square, panorama -> scope,
 * skyline -> landscape, headshot -> portrait). Anything else is square, the
 * shape the image models are trained on.
 */
export function autoAspectFromPrompt(prompt: string): string {
  const explicit = /(?<![\d.:])(\d{1,2}(?:\.\d+)?:\d{1,2})(?![\d:])/.exec(prompt);
  if (explicit && IMAGE_ASPECTS.some((a) => a.label === explicit[1])) return explicit[1];
  for (const [pattern, label] of AUTO_RULES) {
    if (pattern.test(prompt)) return label;
  }
  return "1:1";
}

const AUTO_RULES: ReadonlyArray<readonly [RegExp, string]> = [
  [/\b(logo|icon|emblem|avatar|sticker|badge|profile (?:picture|photo)|square)\b/i, "1:1"],
  [/\b(panoram\w*|ultra[- ]?wide|anamorphic|cinemascope|banner)\b/i, "2.39:1"],
  [/\b(phone wallpaper|mobile wallpaper|lock ?screen|vertical (?:photo|poster|shot|video))\b/i, "9:16"],
  [/\b(landscape|cityscape|skyline|seascape|vista|wide[- ]?angle|wide shot|establishing shot|widescreen|desktop wallpaper)\b/i, "16:9"],
  [/\b(portrait|headshot|selfie|full[- ]?(?:body|length)|character (?:design|sheet)|fashion)\b/i, "3:4"],
];

export interface ResolvedShape {
  /** The concrete aspect label ("Auto" is resolved away). */
  aspectLabel: string;
  width: number;
  height: number;
}

/** The exact shape one still-image generation will request. */
export function resolveImageShape(
  aspect: string,
  tier: ResolutionTier,
  prompt: string
): ResolvedShape {
  const requested = aspect === AUTO_ASPECT ? autoAspectFromPrompt(prompt) : aspect;
  const ratio = ratioOfLabel(requested);
  const aspectLabel = ratio === null ? "1:1" : requested;
  const { width, height } = imageShape(ratio ?? 1, tier);
  return { aspectLabel, width, height };
}

/** "1376 x 768" display form used in hints and badges. */
export function formatShape(width: number, height: number): string {
  return `${width}×${height}`;
}
