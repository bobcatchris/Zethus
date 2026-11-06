// The Prompt+ rewrite as a thing the user holds, not a thing that overwrites what they typed (Z-159 / Z-161).
//
// Before this, a rewrite went straight into the prompt field: the words the user wrote were gone the moment
// the language model answered, with no preview, no copy and no way back. The card shows the rewrite in its own
// editable box and nothing reaches the prompt field until Accept is pressed, so every rule here is about the
// state of that box. Kept out of the component so the probe can pin the behaviour without a DOM.

/** A rewrite waiting to be accepted, with the text it was generated from. */
export interface EnhanceDraft {
  /** The rewrite, as the user may have edited it in the card. */
  text: string;
  /** The prompt field's text at the moment the rewrite was asked for. */
  source: string;
  /** What the engine timed the rewrite at, or null when it did not say. */
  seconds: number | null;
}

/**
 * True when the prompt field no longer holds the text this rewrite was made from: the rewrite describes a
 * prompt that is not on screen any more, so the card says so and offers a re-run instead of silently
 * offering to replace the new text with a rewrite of the old one.
 */
export function draftIsStale(draft: EnhanceDraft | null, prompt: string): boolean {
  if (draft === null) return false;
  return draft.source.trim() !== prompt.trim();
}

/** The card's own label for what pressing Accept would do, given the two texts. */
export function acceptLabel(draft: EnhanceDraft | null, prompt: string): string {
  if (draft === null || !draft.text.trim()) return "Accept & Replace";
  return draftIsStale(draft, prompt) ? "Accept & Replace my edit" : "Accept & Replace";
}

/**
 * Whether the enhance buttons may fire: never twice at once, and the text-only rewrite needs something to
 * rewrite while the vision one needs an image. The prompt field being empty is not a reason to leave the
 * button dead after an error - the user is expected to type and try again (Z-161).
 */
export function canEnhance(opts: {
  busy: boolean;
  hasPrompt: boolean;
  mode: "text" | "text_image";
  hasImage: boolean;
}): boolean {
  if (opts.busy) return false;
  return opts.mode === "text" ? opts.hasPrompt : opts.hasImage;
}

/**
 * The label on the re-run control. A rewrite that no longer matches the prompt field is the case the owner
 * reported as a greyed-out button: the state is "there is something new to rewrite", not "busy".
 */
export function enhanceActionLabel(opts: {
  busy: boolean;
  mode: "text" | "text_image";
  stale: boolean;
}): string {
  const base = opts.mode === "text" ? "Generate (Text only)" : "Generate (Text + Image)";
  if (opts.busy) return "Rewriting...";
  return opts.stale ? `Re-run ${base.toLowerCase()}` : base;
}

/** How the card says what the rewrite cost: the engine's own figure, or nothing when it sent none. */
export function rewriteCostNote(seconds: number | null, words: number): string {
  const count = `${words} ${words === 1 ? "word" : "words"}`;
  if (seconds === null || !Number.isFinite(seconds) || seconds <= 0) return count;
  return `${count} - rewritten in ${seconds < 10 ? seconds.toFixed(1) : Math.round(seconds)} s`;
}

/** Word count of a rewrite, which is what the model families are specified in (LTX: 60-100 words). */
export function wordCount(text: string): number {
  const trimmed = text.trim();
  if (trimmed === "") return 0;
  return trimmed.split(/\s+/).length;
}

/** The clipboard button's own feedback, which reverts on its own after a moment. */
export function copyLabel(copied: boolean): string {
  return copied ? "Copied" : "Copy";
}

/** The longest clip the enhancer is told about, in seconds: the gateway's own cap (EnhanceRequest.duration_seconds, Z-648). */
export const ENHANCE_MAX_DURATION_S = 120;

/**
 * The selected clip's length for the enhancer (Z-648), or null when there is no clip or the length is not a positive
 * number. Rounded to milliseconds and capped at the gateway's maximum, so the value sent is always one it accepts.
 */
export function enhanceDurationSeconds(seconds: number | null | undefined): number | null {
  if (typeof seconds !== "number" || !Number.isFinite(seconds) || seconds <= 0) return null;
  return Math.min(ENHANCE_MAX_DURATION_S, Math.round(seconds * 1000) / 1000);
}
