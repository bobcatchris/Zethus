// M458 Z-644 Studio mirror (Argon msg-459 ruling 2, msg-475): a denoise below 1.0 on the families that name it needs a
// picture to act on. The gateway refuses it (422) with `check_denoise` in backend/app/main.py on main; this module
// decides the same refusal first, so the Studio names it in its own words before a run is sent, in the shape
// `continuation.ts` already uses.
//
// The gateway's rule, mirrored term for term: the family is in DENOISE_NEEDS_INPUT_IMAGE, the denoise is below 1.0,
// and the run carries no start picture (image_b64 or image_path; the Studio's start image is the imageStartUrl).
// A denoise of 1.0 or above is never refused; neither is any family outside the set.

/** The families whose denoise below 1.0 acts on the first frame (mirrors `DENOISE_NEEDS_INPUT_IMAGE` on main). */
export const DENOISE_NEEDS_INPUT_FAMILIES: readonly string[] = ["ltx25_uncensored", "ltx23_uncensored"];

/** True when the family is one of those that need a picture for a partial denoise. */
export function denoiseNeedsInput(family: string | null | undefined): boolean {
  return family !== null && family !== undefined && DENOISE_NEEDS_INPUT_FAMILIES.includes(family);
}

/** The denoise as the gateway's `:g` format prints it (six significant figures, no trailing zeros): 0.5, 0.75, 0.15. */
function denoiseWords(denoise: number): string {
  return String(Number(denoise.toPrecision(6)));
}

/**
 * The Studio's refusal for this run, or null when it may be sent. `hasInputImage` is whether the run carries a start
 * picture (the rack's first frame, the stage's still, or the animate source).
 */
export function denoiseRefusal(
  denoise: number,
  family: string | null | undefined,
  hasInputImage: boolean,
): string | null {
  if (!denoiseNeedsInput(family) || denoise >= 1.0 || hasInputImage) return null;
  return `Denoising ${denoiseWords(denoise)} needs a picture to act on here: attach a first frame, or set denoising strength to 1.00.`;
}
