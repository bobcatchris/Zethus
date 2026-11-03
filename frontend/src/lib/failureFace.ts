/**
 * What a stopped or refused shot says to the person who asked for it (Z-307, Z-310).
 *
 * Two failures reached the stage in words that were true but described the wrong event:
 *
 *   * a 409 ("a job is already running") arrived as the gateway's `detail`, the caller set `status: "error"`,
 *     and the stage printed it under **"Render failed"** - although nothing was rendered and nothing failed
 *     (Z-310);
 *   * a job the runtime spill guard stopped carried no words at all. The guard emits `vram_violation` with its
 *     reason and then cancels the job, and the shot settled as a cancel - so after a reload the stage told the
 *     person *they* had stopped a render the machine had stopped for them (Z-307).
 *
 * The wording lives here so the stage, the store's patch and the probe cannot disagree about it, and so the
 * ordinary failure face stays byte-identical: every string below the two new kinds is copied from the stage's
 * own text, not paraphrased.
 *
 * A face is a heading, a tone and two lines: the sentence a person reads, and the technical detail kept under
 * it for whoever wants it. `tone: "neutral"` means the shot was not a failed render - do not paint it crimson.
 */

/** The kinds this module gives a face of their own. `core_disconnect` is the banner's (Z-125), not this face's. */
export type FailureKind = "core_disconnect" | "busy" | "vram_violation" | "engine_failure";

export interface FailureFace {
  /** The one line above the sentence. */
  heading: string;
  /** Crimson is a failed render; neutral is a shot that never started or was stopped on purpose. */
  tone: "crimson" | "neutral";
  /** The sentence a person reads first. */
  sentence: string;
  /** The technical words as they arrived, for the line under it; null when there are none worth keeping. */
  detail: string | null;
}

/** Z-310's heading, verbatim: the shot was refused before it began, so it did not fail. */
export const BUSY_HEADING = "Not started: a job is already running";

/** Z-307's heading: the guard stopped it, and that is a decision about the machine, not about the prompt. */
export const GUARD_HEADING = "Stopped to protect the GPU";

/** What a 409 says under its heading. The shot is untouched, so it can simply be sent again later. */
export const BUSY_SENTENCE =
  "Another render is using the engine, so this shot was never started. Its prompt and settings are unchanged - regenerate it when the running one finishes.";

/**
 * What a guard stop says under its heading. It names the memory the guard is protecting (rule 4's spill, not
 * the person's Stop button), says the spill **happened** rather than that it was prevented - the guard cancels
 * on two successive readings, so by the time it stopped the job the memory was already in host RAM - and gives
 * an action that changes the outcome (a shorter clip, which ran with 0.0 MB judged spill at 481 frames where
 * 601 breached the bar on the shipped bank).
 *
 * It says nothing about what the **next** job of the same length will do, and the clause that did was removed
 * (Z-344 follow-up, Argon msg-160 section 1). "Running the same length again stops the same way" was true of the
 * bank that cancelled this job and stopped being true when Z-330's geometry bank landed: the rule arm ran the
 * same 601 frames at 0.0 MB judged spill in 489.78 s. A sentence about what this machine just did is a reading;
 * a sentence about what it will do next is a prediction, and this project has already paid for those.
 */
function guardSentenceFor(clip: string): string {
  return `The engine stopped ${clip} because it began using shared GPU memory - the card's overflow, which Windows pages through the CPU and which slows every render on this machine. A shorter clip runs on this card.`;
}

/** The sentence for a shot that does not know its own length (an image, an item stored before `frames`). */
export const GUARD_SENTENCE = guardSentenceFor("this render");

/** The guard's sentence, naming the clip when the shot knows how many frames it asked for (Z-344). */
export function guardSentence(frames?: number | null): string {
  return typeof frames === "number" && Number.isFinite(frames) && frames > 0
    ? guardSentenceFor(`this ${Math.round(frames)}-frame clip`)
    : GUARD_SENTENCE;
}

/** The stage's own words for an ordinary failure, kept exactly as they were before this module existed. */
const DEFAULT_SENTENCES = {
  upscale:
    "The engine could not enlarge this shot. It may already be as large as the upscaler goes. Regenerate repeats the upscale.",
  inpaint: "The engine could not redraw the painted area. Regenerate tries it again.",
  render: "The engine rejected this shot. Adjust the prompt and regenerate.",
} as const;

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

/**
 * The kind a refusal's HTTP status earns, or null for an ordinary failure (Z-310). 409 is the gateway's
 * single-job lock: another job is running, so this request was never started. 422 / 501 (a request it will not
 * run) and 503 (worker down) are ordinary failures and keep the crimson face - they are not this module's to
 * reword.
 */
export function refusalKindOf(status: number): "busy" | null {
  return status === 409 ? "busy" : null;
}

/** The face an item's failure gets. Never null: an unclassified failure keeps the face it had before. */
export function failureFaceOf(item: {
  failureKind?: string | null;
  failure?: string | null;
  action?: string | null;
  /** The clip length the shot asked for, so a guard stop can name it (Z-344). */
  frames?: number | null;
}): FailureFace {
  const detail = text(item.failure) || null;

  if (item.failureKind === "busy") {
    return { heading: BUSY_HEADING, tone: "neutral", sentence: BUSY_SENTENCE, detail };
  }
  if (item.failureKind === "vram_violation") {
    return { heading: GUARD_HEADING, tone: "neutral", sentence: guardSentence(item.frames), detail };
  }
  if (item.failureKind === "reattach_unknown") {
    // Z-300's third state, kept here when this module absorbed the stage's branch: the shot's own `failure` IS
    // the sentence (which read failed, and after how long), so there is no separate detail line to print.
    return {
      heading: "Outcome not confirmed",
      tone: "neutral",
      sentence:
        detail ??
        "The gateway did not answer about this job. Whether this shot finished is unknown, so nothing here was changed.",
      detail: null,
    };
  }

  const upscale = item.action === "upscale";
  const inpaint = item.action === "inpaint";
  const heading = upscale ? "Upscale failed" : inpaint ? "Repaint failed" : "Render failed";
  const plainSentence = upscale
    ? DEFAULT_SENTENCES.upscale
    : inpaint
      ? DEFAULT_SENTENCES.inpaint
      : DEFAULT_SENTENCES.render;
  if (item.failureKind === "engine_failure") {
    // Z-353: an ordinary job failure keeps the face this stage has always shown and puts the engine's own
    // sentence **under** it. The heading and the sentence are unchanged on purpose - "Render failed / Adjust the
    // prompt and regenerate" is still true, and it is what a failure with no words keeps - while the line beneath
    // is the only thing that says what to change: a core refusal at 721 frames names the latent, the element count
    // and the fix ("decode it in tiles"), and it used to be dropped before it reached the screen.
    return { heading, tone: "crimson", sentence: plainSentence, detail };
  }
  return {
    heading,
    tone: "crimson",
    // the gateway's words when it gave any, which is what the stage showed before this module existed
    sentence: detail ?? plainSentence,
    detail: null,
  };
}
