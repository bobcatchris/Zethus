// Z-387: what the Studio says while a rewrite is in flight.
//
// The defect this exists for, measured by Argon at 00:25 on the owner's first click: `POST /api/v1/prompt/enhance`
// waited 120 s, the worker cold-loaded the Qwen 9B enhancer and compiled 1,113 Triton kernel files over about six
// minutes, the gateway cancelled, and the Studio showed a spinning button that said nothing for two minutes and
// then a 504. A dead button is not a wait - the owner cannot tell a slow first click from a hang.
//
// **Why this line carries no gateway number.** ZCode-1's design (00:54) replaces the flat 120 s total with an idle
// timeout - give up only after a stretch with no event for this job - under a hard ceiling. Both bounds are
// server-side constants that will move, and a client that prints one is wrong the hour it lands (the same mistake
// as the "lands tonight" line in the launch note). So the wait line names **elapsed time**, which the client owns,
// and the engine behaviour, which does not change with the bound. The gateway's own sentence - which will carry
// the last stage it saw - arrives as the 504's `detail` and is already rendered by the error path.
//
// **Why no stage text while waiting.** The gateway mints the enhance job's id server-side and returns it only with
// the answer, so the telemetry packets that carry the worker's `stage_changed` and token progress cannot be
// attributed to this call without guessing. When the gateway names the job (Z-387's half b), the stage line plugs
// in here without changing the call site.
//
// Pure: no clock inside, no React, no fetch. The caller passes elapsed milliseconds.

/** The first click after the engine starts is the slow one, and it is slow for a reason worth naming. */
export const FIRST_USE_NOTE =
  "The first rewrite after the engine starts loads the language model and compiles its kernels; that can take " +
  "minutes. Later clicks are seconds.";

/** `0:42`, or `42 s` under a minute. Two shapes, so a number is never read as the other unit. */
export function waitClock(seconds: number): string {
  const whole = Math.max(0, Math.round(seconds));
  if (whole < 60) return `${whole} s`;
  const minutes = Math.floor(whole / 60);
  const rest = whole % 60;
  return `${minutes}:${String(rest).padStart(2, "0")}`;
}

/**
 * The line under the rewrite buttons while the call is open. `firstAttempt` is the first rewrite of this page
 * session - the one most likely to be paying for a cold load, and the one the owner has no reason to expect to be
 * slow.
 *
 * Every branch says how long the click has been open. None of them claims to know a bound, because none of them
 * can: the gateway's idle bound and ceiling are its own, and they are being changed while this ships.
 */
export function enhanceWaitText(elapsedMs: number, firstAttempt: boolean): string {
  const seconds = Math.max(0, elapsedMs) / 1000;
  if (seconds < 3) return "Sending the rewrite to the engine...";
  if (seconds >= 60) {
    const tail = firstAttempt
      ? FIRST_USE_NOTE
      : "A cold load can take minutes; a warm click is seconds.";
    return `Still waiting at ${waitClock(seconds)}. ${tail}`;
  }
  if (seconds >= 20) {
    return firstAttempt
      ? `Still waiting at ${waitClock(seconds)}. ${FIRST_USE_NOTE}`
      : `Still waiting at ${waitClock(seconds)}. The engine has not answered yet.`;
  }
  return `Waiting on the language model - ${waitClock(seconds)}.`;
}

/** The sentence under the buttons before the first rewrite of a session, or null once one has run. */
export function firstUseWarning(firstAttempt: boolean): string | null {
  return firstAttempt ? FIRST_USE_NOTE : null;
}
