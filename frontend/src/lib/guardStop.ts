/**
 * A job the runtime spill guard stopped is not a cancel (Z-307).
 *
 * The guard (rule 4) samples the worker's shared GPU memory, and on a breach it emits `vram_violation` with the
 * reason and the process whose counter broke, then sets the job's cancel flag. The worker unwinds through
 * `JobCancelled` and lands a plain `job_cancelled` - **no reason, no code** (`backend/app/engine/worker.py`:
 * the `job_cancelled` emit carries latency and VRAM figures, never the guard's words).
 *
 * So the only evidence that this cancel was the guard's is the `vram_violation` event that preceded it, and the
 * Studio has to keep that word itself. This module reads it off the wire; the store holds it by job id until
 * the shot it belongs to is patched, and `lib/failureFace.ts` says what the person then reads.
 *
 * Nothing here decides whether a stop is a breach - the worker did that, and re-judging its figures in the
 * browser would be a second opinion nobody asked for.
 */

/** The guard's own account of one stopped job. */
export interface GuardStop {
  /** The job the guard stopped: the only thing that ties the event to a shot. */
  jobId: string;
  /** The worker's reason, verbatim (e.g. "shared GPU memory spill: 812.4 MB (limit 0.0 MB)"). */
  reason: string;
  /** Whose counter breached: "worker", "core" or "card"; empty when the event did not say. */
  process: string;
}

function record(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null ? (value as Record<string, unknown>) : null;
}

function text(value: unknown): string {
  return typeof value === "string" ? value.trim() : "";
}

/**
 * The guard stop a `vram_violation` event describes, or null when it is not one (another event, or one with no
 * job id - a reading that belongs to no shot cannot be shown on one). Never throws.
 */
export function readGuardStop(raw: unknown): GuardStop | null {
  const wire = record(raw);
  if (wire === null) return null;
  if (text(wire.event) !== "vram_violation") return null;
  const jobId = text(wire.job_id);
  if (jobId === "") return null;
  return { jobId, reason: text(wire.reason), process: text(wire.process) };
}

/**
 * The patch a guard stop puts on its shot: the stage's neutral "Stopped to protect the GPU" face with the
 * worker's reason kept as its detail line. `status: "error"` only because that is the face the stage renders
 * for a shot that will not produce a picture; the tone, not the status, is what tells the person it was a stop.
 */
export function guardStopPatch(stop: GuardStop): {
  status: "error";
  failure?: string;
  failureKind: "vram_violation";
} {
  return stop.reason === ""
    ? { status: "error", failureKind: "vram_violation" }
    : { status: "error", failure: stop.reason, failureKind: "vram_violation" };
}
