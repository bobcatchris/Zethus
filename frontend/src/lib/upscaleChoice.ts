// Upscale choice: what a still can be enlarged to, and what each choice gives.
//
// The fast upscaler always runs at 4x. A smaller factor is that result brought down again, so 2x keeps the
// detail the network drew without enlarging the picture's own grain as far (skin reads natural when looked at
// closely), and 4x gives the most pixels. The engine holds every result to a longest edge (`edge`): a factor
// that would pass it is cut to fit, and a picture already at it cannot grow. The sizes here follow the same
// rule as the engine (engine/mosr.py `fit_scale`), so the menu shows the picture the engine will make;
// tools/ops/probe_upscale_plumbing.py runs the two against each other.

/** The factors a still can be enlarged by. */
export type StillScale = 2 | 4;

export const STILL_SCALES: readonly StillScale[] = [2, 4];

/** What the Upscale button does until a choice is made: the network's full factor. */
export const DEFAULT_STILL_SCALE: StillScale = 4;

/** What each factor is for, in the words the menu shows. */
export const SCALE_HINTS: Record<StillScale, string> = {
  2: "Natural skin",
  4: "Maximum resolution",
};

/** Hint of a factor the limit cut short: it is neither of the two any more. */
export const LIMITED_HINT = "Largest size";

export function isStillScale(value: unknown): value is StillScale {
  return value === 2 || value === 4;
}

export interface UpscaleOption {
  /** The factor to ask the engine for. */
  scale: StillScale;
  /** What the menu calls it: "2x", or the factor the limit left when it cut the request short ("2.73x"). */
  label: string;
  hint: string;
  /** The picture this makes; unset when the size of the source is not known. */
  width?: number;
  height?: number;
  /** The size limit cut the factor short of what was asked for. */
  limited: boolean;
}

/** Python's `round()`: a half goes to the even neighbour, which is how the engine rounds a size. */
export function roundHalfEven(value: number): number {
  const floor = Math.floor(value);
  const diff = value - floor;
  if (diff < 0.5) return floor;
  if (diff > 0.5) return floor + 1;
  return floor % 2 === 0 ? floor : floor + 1;
}

/**
 * Size of `width` x `height` enlarged by `scale`, with the longest edge held to `edge` px: the engine's
 * `fit_scale`. `factor` is the factor really applied. Null for a picture that is already at the limit.
 */
export function upscaledSize(
  width: number,
  height: number,
  scale: number,
  edge: number
): { width: number; height: number; factor: number } | null {
  if (!(width > 0 && height > 0)) return null;
  const factor = Math.min(scale, edge / Math.max(width, height));
  if (factor <= 1) return null;
  return {
    width: Math.max(1, roundHalfEven(width * factor)),
    height: Math.max(1, roundHalfEven(height * factor)),
    factor,
  };
}

/** A factor as the menu writes it: whole when it is one, two decimals at most otherwise. */
export function formatFactor(factor: number): string {
  return `${Number(factor.toFixed(2))}x`;
}

/**
 * The choices for a still of the given size, smallest first. A factor the limit cuts to the picture the
 * smaller one already makes is not listed twice. With the size unknown (an imported photo whose pixels
 * have not been read) both factors are offered as asked, without a size. Empty when the still cannot grow.
 */
export function upscaleOptions(size: { width: number; height: number } | null, edge: number): UpscaleOption[] {
  const options: UpscaleOption[] = [];
  for (const scale of STILL_SCALES) {
    if (!size) {
      options.push({ scale, label: `${scale}x`, hint: SCALE_HINTS[scale], limited: false });
      continue;
    }
    const made = upscaledSize(size.width, size.height, scale, edge);
    if (!made) continue;
    const previous = options[options.length - 1];
    if (previous && previous.width === made.width && previous.height === made.height) continue;
    const limited = made.factor < scale;
    options.push({
      scale,
      label: limited ? formatFactor(made.factor) : `${scale}x`,
      hint: limited ? LIMITED_HINT : SCALE_HINTS[scale],
      width: made.width,
      height: made.height,
      limited,
    });
  }
  return options;
}

/**
 * The option the main button runs: the one for the factor asked for. A factor that is not listed (the limit
 * folded it into a smaller one) runs the largest option up to it, else the smallest. Null for an empty list.
 */
export function pickOption(options: readonly UpscaleOption[], preferred: StillScale): UpscaleOption | null {
  if (options.length === 0) return null;
  let pick = options[0];
  for (const option of options) if (option.scale <= preferred) pick = option;
  return pick;
}

/** The longest side of a shot whose size is known; undefined when it is not. */
export function longestEdge(size: { width?: number; height?: number } | undefined): number | undefined {
  return size ? Math.max(size.width ?? 0, size.height ?? 0) || undefined : undefined;
}

/**
 * What the Stage and the Timeline call an enlargement: "Upscaled 2x". The factor is the one asked for, unless
 * the size limit cut it short; then it is the factor that was made, worked out from the two longest edges
 * (`madeEdge` is given once the result is in, since until then the item holds its source's size).
 */
export function upscaleLabel(
  asked: number | undefined,
  sourceEdge: number | undefined,
  madeEdge: number | undefined
): string {
  const made = sourceEdge && madeEdge ? madeEdge / sourceEdge : undefined;
  const factor = made !== undefined && (asked === undefined || made < asked - 0.005) ? made : asked;
  return factor !== undefined && factor > 1 ? `Upscaled ${formatFactor(factor)}` : "Upscaled";
}

/** "5504 x 3072" for the menu; empty when the size is not known. */
export function formatSize(option: Pick<UpscaleOption, "width" | "height">): string {
  return option.width && option.height ? `${option.width}\u00d7${option.height}` : "";
}
