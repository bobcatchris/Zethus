// One bounded read of the gateway (Z-292 criterion 6).
//
// A hung gateway is not an unreachable one, and `fetch` cannot tell the difference: it has no timeout of
// its own, so a socket that accepts and never answers leaves the promise pending forever. The Studio's
// catalogue call awaited that promise with `status: "loading"` already set, so the panel spun with its own
// rescan button disabled and the RETRY branch - which only the rejection path reaches - never rendered. The
// health poll was worse: `readHealth` mapped a rejection to `{}` but a hang never settles, so the pill kept
// its last claim on screen and every tick stacked another pending request on the same dead socket.
//
// This wraps one read in a deadline and reports which of the three things happened, so a caller can say
// "the catalogue did not answer within 15 s" instead of "gateway unreachable". They are different facts,
// and only one of them is fixed by starting the backend.
//
// The deadline is a floor on the user's wait, not a cure for a slow gateway. If the gateway answers inside
// its own bound (Z-292 criterion 3, the blocking probe on the event loop), this never fires - and the
// catalogue's bound is deliberately generous, because a cold scan of the weight store is legitimately slow.
//
// What is deliberately NOT bounded, so a later reader does not "fix" it (Z-300). A bound is only honest where
// the caller can act on the failure; on a dispatch it would report a failure for work that is running:
//   * `postJob` (generate, upscale) and `dispatchCancel` - the answer is the gateway accepting a job; a timeout
//     would leave a job running while the Studio says it failed, and there is no idempotent retry.
//   * `dispatchEnhancePrompt` - the gateway waits up to 120 s for the worker by design (its own comment).
//   * `dispatchUnloadGpu`, `dispatchConcatExport` - freeing VRAM and an ffmpeg re-encode legitimately take
//     seconds to tens of seconds.
//   * `lib/waveform.ts` - a media file stream, not a gateway document.
//   * `toSendableImage` - a `blob:` URL, which resolves from memory and has no socket to hang on.
//   * `PhoneAccess` - the dev server's LAN link list, not the gateway.
//   * `OutputGallery`'s open-folder POST - fire and forget: nothing on screen waits on it, so a bound would
//     only turn an invisible hang into an invisible log line.

/** How long the catalogue read may stay open. A cold scan of a 586 GiB store is slow; a hang is not. */
export const CATALOGUE_TIMEOUT_MS = 15_000;

/** How long one health read may stay open. The poll ticks every 10 s, so this always settles first. */
export const HEALTH_TIMEOUT_MS = 4_000;

/**
 * One small gateway document the panel waits on that is neither health nor the catalogue: the settings the
 * hardware panel writes, the family list behind the sampling controls, one job's record. Same size class as a
 * health read, and the same reason to be bounded - the caller has already put itself in a waiting state by the
 * time the answer is due (Z-300).
 */
export const SMALL_READ_TIMEOUT_MS = 4_000;

export type BoundedRead =
  | { kind: "ok"; res: Response }
  | { kind: "timeout"; afterMs: number }
  | { kind: "unreachable"; reason: string };

/**
 * `fetch` with a deadline. Never throws: an abort is a `timeout`, anything else a failed connect is
 * `unreachable`, and a response of any status is `ok` (the status is the caller's to judge, as before).
 */
export async function boundedFetch(
  input: string,
  init: RequestInit = {},
  timeoutMs: number
): Promise<BoundedRead> {
  const controller = new AbortController();
  let timedOut = false;
  const timer = setTimeout(() => {
    timedOut = true;
    controller.abort();
  }, timeoutMs);
  try {
    const res = await fetch(input, { ...init, signal: controller.signal });
    return { kind: "ok", res };
  } catch (err) {
    // the abort we raised is ours; any other rejection is the gateway being away
    if (timedOut) return { kind: "timeout", afterMs: timeoutMs };
    return {
      kind: "unreachable",
      reason: err instanceof Error ? err.message : "the gateway could not be reached",
    };
  } finally {
    clearTimeout(timer);
  }
}

/** The sentence a timed-out read leaves on screen: what waited, and for how long. */
export function timeoutSentence(what: string, afterMs: number): string {
  return `${what} did not answer within ${Math.round(afterMs / 1000)} s.`;
}

/**
 * The sentence for a read that could not answer at all, whichever of the two ways it failed (Z-300).
 *
 * A timeout and a refused connect are different facts, and neither of them is "the thing you asked about is not
 * there". Callers that used to fold both into an empty value now carry this sentence instead, so the panel can
 * say what happened rather than what it assumed.
 */
export function unansweredSentence(what: string, read: Exclude<BoundedRead, { kind: "ok" }>): string {
  return read.kind === "timeout"
    ? timeoutSentence(what, read.afterMs)
    : `${what} could not be reached.`;
}
