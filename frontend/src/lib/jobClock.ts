/**
 * How long the render on the stage has been going (Z-346).
 *
 * A 30-second clip runs 10 to 35 minutes (msg-153; unmeasured on the core route until window 2b), and the Studio
 * showed a bar and no time at all. Nothing in the page measured the job: the store kept `lastPacketAt` (Z-341's
 * stall clock) and the wire's `eta_s`, and `eta_s` is absent on the core route - so the one number an owner wants
 * on a long job, how long it has been running, did not exist anywhere.
 *
 * The clock is a stamp, not a count. Counting seconds on a timer drifts, stops when the tab is throttled, and
 * cannot survive a re-attach; one timestamp read against `Date.now()` cannot do any of those. So this module
 * holds a start, and everything else is a subtraction.
 *
 * **What the stamp is measured from, and why the word beside it changes.** A job submitted by this page starts
 * at the submit - `dispatchGenerate` stamps it before the request leaves, so the queue wait and the cold load
 * count, which is what the owner is waiting through. A job this page met mid-flight cannot use that: after a
 * reload (or an "Ask again" re-attach, Z-043/Z-300) the true start is on a page that no longer exists, and the
 * gateway keeps no start time for a running job (`job_records.py` writes terminal records only). Stamping the
 * re-attach's first packet and calling the result "elapsed" would tell the owner a six-minute job was five
 * seconds old - the Z-157 shape, a number made sticky by the surface that prints it. So the stamp is honest about
 * itself: `restarted` rides on the clock, and the reading is worded "WATCHING" instead of "ELAPSED" when the
 * clock began after the job did.
 *
 * **Nothing here is a prediction.** The clock measures backwards only: it says what has happened, never what is
 * left. `etaText` (Z-341) is the one place that guesses forward, and the core route leaves it at "ETA —".
 *
 * Pure, no React, no store: the probe drives these directly (`tools/ops/probe_job_clock.mjs`).
 */
import { formatSeconds } from "@/lib/longJob";

/** One job's clock. A job id is null until the wire names the job the submit became. */
export interface JobClock {
  /** The job this clock is about, once a packet has named it; null while a submit is unanswered. */
  jobId: string | null;
  /** `Date.now()` at the submit, or at the first packet after a re-attach; null while waiting for that packet. */
  startedAtMs: number | null;
  /**
   * True when the start came from a re-attach rather than a submit: the job was already running when this page
   * first saw it, so the reading is time watched, not time taken.
   */
  restarted: boolean;
  /** `Date.now()` at the terminal event; null while the job runs (or if it never reported an end). */
  stoppedAtMs: number | null;
}

export const JOB_CLOCK_IDLE: JobClock = {
  jobId: null,
  startedAtMs: null,
  restarted: false,
  stoppedAtMs: null,
};

/**
 * The stamp a submit writes.
 *
 * `jobId` is null because the gateway mints the id, not the Studio: the submit knows it asked for a render, not
 * what the render will be called. The first packet that names a job adopts this clock, and keeps this start -
 * the wait between the click and the first packet is part of what the owner is waiting through.
 */
export function submitClock(nowMs: number): JobClock {
  if (!Number.isFinite(nowMs)) return JOB_CLOCK_IDLE;
  return { jobId: null, startedAtMs: nowMs, restarted: false, stoppedAtMs: null };
}

/**
 * The stamp a re-attach writes: a job id and no start yet.
 *
 * The start is deliberately left null. `planReattach` says "running" from a gateway read, and the first packet is
 * the first moment this page can honestly say when its own clock began; stamping the re-attach instead would put
 * a start on a job whose packets had not arrived. If no packet ever arrives the reading stays absent rather than
 * counting from a click.
 */
export function reattachClock(jobId: string): JobClock {
  if (jobId === "") return JOB_CLOCK_IDLE;
  return { jobId, startedAtMs: null, restarted: true, stoppedAtMs: null };
}

/**
 * A packet arrived that names a job: give the clock its job, or start it.
 *
 * Four cases, and the fourth is the one that keeps a stale clock from leaking onto the next render:
 *
 * - **A submit waiting for its job** (`startedAtMs` set, `jobId` null): adopt the id, keep the start.
 * - **A re-attach waiting for its first packet** (`startedAtMs` null): start now, and it stays a re-attach.
 * - **The same job**: nothing to do, so the same object comes back and no subscriber re-renders.
 * - **A different job than the one the clock holds**: this page's clock is about a job that is not the one
 *   speaking - a submit that was refused, a job cancelled while its id was still held - so the clock is taken
 *   over by the job that is really running, starting now, and it is not an "elapsed" start because this page did
 *   not see this job begin.
 */
export function adoptPacket(clock: JobClock, jobId: string, nowMs: number): JobClock {
  if (jobId === "" || !Number.isFinite(nowMs)) return clock;
  if (clock.jobId === jobId) {
    if (clock.startedAtMs !== null) return clock;
    return { ...clock, startedAtMs: nowMs };
  }
  if (clock.jobId === null && clock.startedAtMs !== null) {
    return { ...clock, jobId };
  }
  // A job this page did not submit, or a different job than the clock was about.
  return { jobId, startedAtMs: nowMs, restarted: true, stoppedAtMs: null };
}

/**
 * The job ended: stop the clock where it is.
 *
 * A stopped clock is frozen, not cleared. The stage keeps the finished shot and its last telemetry, so the
 * duration stays readable after the render lands; a cleared clock would make the same surface show nothing a
 * second after showing a number.
 */
export function stopClock(clock: JobClock, nowMs: number): JobClock {
  if (clock.startedAtMs === null || clock.stoppedAtMs !== null) return clock;
  return { ...clock, stoppedAtMs: Number.isFinite(nowMs) ? nowMs : clock.startedAtMs };
}

/**
 * Seconds this page has been watching the job, or null when it cannot say.
 *
 * Null has three causes and they are the same answer - no reading: nothing submitted, a re-attach whose first
 * packet has not arrived, or a clock that was never started. A 0 would be a reading, and none of those is one.
 */
export function elapsedSeconds(clock: JobClock, nowMs: number): number | null {
  if (clock.startedAtMs === null || !Number.isFinite(nowMs)) return null;
  const end = clock.stoppedAtMs !== null ? clock.stoppedAtMs : nowMs;
  return Math.max(0, (end - clock.startedAtMs) / 1000);
}

/** The word before the number, which is what keeps the number from claiming more than it measured. */
export const ELAPSED_WORD = "ELAPSED";
export const WATCHED_WORD = "WATCHING";

/**
 * The reading: "ELAPSED 12:04", or "WATCHING 0:31" for a job this page met in flight.
 *
 * One reading, on every surface that shows it - the stage's counter pill and the hardware console's ETA row.
 * Two clocks would be two numbers to reconcile, and the second one is always the one that is wrong.
 */
export function elapsedLabel(clock: JobClock, nowMs: number): string | null {
  const seconds = elapsedSeconds(clock, nowMs);
  if (seconds === null) return null;
  return `${clock.restarted ? WATCHED_WORD : ELAPSED_WORD} ${formatSeconds(seconds)}`;
}

/**
 * How long a finished job took, for the shot to keep (owner msg-35: the time vanished with the pill the moment the clip landed).
 *
 * Only a job this page SUBMITTED has one: the clock started at the click, so the queue wait and the cold load count, which is what
 * the owner waited through. A job the page met in flight (`restarted`) has only time watched, and a shot must not keep that as the
 * time it took, so the answer is null. A clock about another job is null too. `nowMs` stands in for a terminal that has not
 * stopped the clock yet (the terminal event records the outcome just before it stops the clock).
 */
export function tookSeconds(clock: JobClock, jobId: string, nowMs: number): number | null {
  if (clock.restarted) return null;
  if (clock.jobId !== null && jobId !== "" && clock.jobId !== jobId) return null;
  const seconds = elapsedSeconds(stopClock(clock, nowMs), nowMs);
  return seconds === null ? null : Math.round(seconds * 10) / 10;
}

/** "47 s", "2 min 05 s", "1 h 02 min": the time a shot took, in words rather than a clock face. */
export function formatTook(seconds: number): string {
  if (!Number.isFinite(seconds) || seconds < 0) return "";
  const whole = Math.round(seconds);
  if (whole < 60) return `${whole} s`;
  const minutes = Math.floor(whole / 60);
  if (minutes < 60) return `${minutes} min ${String(whole % 60).padStart(2, "0")} s`;
  return `${Math.floor(minutes / 60)} h ${String(minutes % 60).padStart(2, "0")} min`;
}
