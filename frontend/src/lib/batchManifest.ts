/**
 * Batches and prompt lists (Z-381): the manifest a Studio batch expands into, and the words it stops with.
 *
 * The Studio runs one job at a time - the gateway holds the lock and answers a second submit with 409 (Z-310,
 * `failureFace.BUSY_HEADING`) - so a batch is not a second dispatch path: it is a manifest of ordinary shots,
 * each sent through the same single-job door in order, the next only after the one before it has settled.
 *
 * The manifest rules, copied from the reference's line-processing rule:
 *   - a prompt list is one prompt per line; blank lines and lines starting with `#` are not shots;
 *   - `shotsPerPrompt` renders each line that many times (a seed sweep of one line is the same rule);
 *   - a locked seed walks (seed, seed + 1, ...) so the sweep is reproducible; an unlocked one randomizes;
 *   - a batch holds at most 24 shots, refused before anything is dispatched rather than after shot 25.
 *
 * The stopping sentences live here so the strip, the store and the probe cannot disagree about them. The guard's
 * sentence is `failureFace.guardSentence` verbatim, not a paraphrase: a batch stopped for the GPU has to say what
 * the guard said (Z-307, Z-344).
 */

import { guardSentence } from "@/lib/failureFace";

/** The most shots one batch may hold. The reference's own cap; a larger list is refused, not silently cut. */
export const BATCH_MAX_SHOTS = 24;

/** How a manifest is built: one prompt per line, or one prompt rendered at successive seeds. */
export type BatchMode = "prompt_list" | "seed_sweep";

export interface BatchShot {
  /** The prompt this shot renders (comments and blank lines already dropped). */
  prompt: string;
  seed: number;
}

export interface BatchManifestInput {
  mode?: BatchMode;
  /** The typed prompt (a seed sweep's only line). */
  prompt?: string;
  /** The list's text: one prompt per line, `#` lines and blanks ignored. */
  promptListText?: string;
  /** Renders per line (1 when the caller does not say). */
  shotsPerPrompt?: number;
  seed?: number;
  /** A locked seed walks; an unlocked one randomizes per shot. */
  seedLocked?: boolean;
  /** The next seed maker, so a probe can pin the walk without Math.random. */
  randomSeed?: () => number;
}

export type BatchManifest =
  | { ok: true; shots: BatchShot[]; refusal: null }
  | { ok: false; shots: []; refusal: string };

/** The prompt lines of a list: trimmed, blanks dropped, `#` comments dropped. */
export function batchPromptLines(text: string | null | undefined): string[] {
  if (typeof text !== "string") return [];
  return text
    .split("\n")
    .map((line) => line.trim())
    .filter((line) => line.length > 0 && !line.startsWith("#"));
}

/** The refusal a manifest over the cap earns, in the same sentence every time. */
export function batchCapRefusal(count: number): string {
  return `A batch holds at most ${BATCH_MAX_SHOTS} shots; this one has ${count}.`;
}

/**
 * Expand a batch into its shots, or refuse it. Nothing is dispatched here; a manifest is data.
 */
export function expandBatchManifest(input: BatchManifestInput): BatchManifest {
  const mode: BatchMode = input.mode === "seed_sweep" ? "seed_sweep" : "prompt_list";
  const lines =
    mode === "seed_sweep"
      ? [(input.prompt ?? "").trim()].filter((line) => line.length > 0)
      : batchPromptLines(input.promptListText ?? input.prompt ?? "");
  const perPrompt =
    typeof input.shotsPerPrompt === "number" && Number.isFinite(input.shotsPerPrompt) && input.shotsPerPrompt >= 1
      ? Math.floor(input.shotsPerPrompt)
      : 1;
  const seedLocked = input.seedLocked === true;
  const makeSeed = input.randomSeed ?? (() => Math.floor(Math.random() * 2 ** 31));
  let next = typeof input.seed === "number" && Number.isFinite(input.seed) ? Math.round(input.seed) : 0;

  const shots: BatchShot[] = [];
  for (const line of lines) {
    for (let i = 0; i < perPrompt; i += 1) {
      shots.push({ prompt: line, seed: seedLocked ? next++ : makeSeed() });
    }
  }
  if (shots.length > BATCH_MAX_SHOTS) return { ok: false, shots: [], refusal: batchCapRefusal(shots.length) };
  return { ok: true, shots, refusal: null };
}

/** "Shot 3 of 12": the strip's position, and the prefix a halt carries. */
export function batchPositionLabel(index: number, total: number): string {
  return `Shot ${Math.max(1, index)} of ${Math.max(1, total)}`;
}

/** What a batch says while it works, and after it ends. `index` is 1-based and names the shot in flight. */
export function batchProgressSentence(index: number, total: number, phase: "running" | "waiting"): string {
  if (phase === "running") return `${batchPositionLabel(index, total)}: rendering`;
  return `${batchPositionLabel(index, total)}: waiting for the engine`;
}

/** A batch stopped on purpose: the shot in flight was stopped, the rest was never sent. */
export function batchStopSentence(index: number, total: number): string {
  return `You stopped ${batchPositionLabel(index, total)}. The rest of the batch was not started.`;
}

/**
 * A batch the guard stopped: the guard's own sentence for the shot that spilled, then the count of what was
 * never started. `frames` is the clip the shot asked for, so the guard can name it (Z-344).
 */
export function batchGuardStopSentence(index: number, total: number, frames?: number | null): string {
  return `${batchPositionLabel(index, total)}: ${guardSentence(frames)} The rest of the batch was not started.`;
}

/** A batch stopped by an ordinary failure: the engine's words, then what was not started. */
export function batchFailureStopSentence(index: number, total: number, detail: string | null | undefined): string {
  const said = typeof detail === "string" && detail.trim() !== "" ? detail.trim() : "the run failed";
  return `${batchPositionLabel(index, total)}: ${said} The rest of the batch was not started.`;
}

/** A batch that reached its end. */
export function batchDoneSentence(total: number): string {
  return `Batch finished: ${Math.max(1, total)} shots`;
}
