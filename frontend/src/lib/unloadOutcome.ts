// What one click on "Unload GPU" actually established (Z-167).
//
// The engine answers the unload route with HTTP 200 in three different situations, and the first cut of the
// Z-164 button read all three as "done" (`5909de8`). `backend/app/main.py:449-470` is the vocabulary:
//
//   status "no_worker",        unloaded False  - the worker process is not running, so nothing was released
//   status "unload_dispatched", unloaded True  - the command was queued but no `manual_unload` ack arrived in 5 s
//   status "unloaded",          unloaded True  - the worker acked, and carries family / unload_s / vram_before_mb /
//                                               vram_after_mb measured on the card
//
// A button that prints one success sentence for all three is a panel claiming something the engine did not say,
// which is the same defect class as Z-152, Z-156, Z-157 and Z-158. This module is pure so the probe can judge the
// mapping without a browser, and so the dock and the settings panel cannot drift apart on it.
//
// The numbers in the sentence are the ones the worker measured, never a rounded promise: `unload_s` is the
// worker's own `time.perf_counter()` delta around the release (`worker.py:830-856`).

/** The shape `dispatchUnloadGpu` returns: the wire's fields, already narrowed to what the panel may use. */
export interface UnloadWire {
  ok: boolean;
  status?: string;
  /** null while the engine has not confirmed either way (Z-649 "unload_pending" and "partial"). */
  unloaded?: boolean | null;
  /** The engine's own sentence for the answer (`core_process.release_engine`); shown as it is written. */
  message?: string;
  /** The core's line: "not running", "stopped", "revived", or "left running: ..." (Z-649). */
  core?: string;
  family?: string | null;
  unload_s?: number;
  vram_before_mb?: number | null;
  vram_after_mb?: number | null;
  error?: string;
}

export type UnloadTone = "released" | "dispatched" | "refused";

export interface UnloadOutcome {
  tone: UnloadTone;
  /** One line for the dock and the settings panel. Always says what happened, never just "done". */
  text: string;
}

const NOT_RUNNING = "Nothing to unload: the engine worker is not running.";
const NOT_CONFIRMED = "Unload sent; the worker did not confirm it within 5 s.";
const NOT_FULLY_RELEASED = "The engine was not fully released; the core or the worker did not confirm the unload.";
/** The fetch floor (`UNLOAD_FETCH_FLOOR_MS`, gateway.ts) passed without an answer: the unload may still complete. */
const NO_ANSWER = "No answer from the engine within 90 s: the unload may still complete; watch the VRAM readout.";

function finiteOrNull(v: number | null | undefined): number | null {
  return typeof v === "number" && Number.isFinite(v) && v >= 0 ? v : null;
}

/** MB, grouped for reading: 12345 -> "12,345". Kept plain (no locale) so the probe can pin the string. */
function mb(v: number): string {
  return Math.round(v)
    .toString()
    .replace(/\B(?=(\d{3})+(?!\d))/g, ",");
}

/**
 * The sentence for one unload response. Unknown statuses are treated as "sent, not confirmed" rather than as
 * success: the panel may understate what happened, but it may not overstate it.
 */
export function unloadOutcome(res: UnloadWire | null | undefined): UnloadOutcome {
  if (!res) return { tone: "refused", text: "The unload request did not complete." };
  if (!res.ok) return { tone: "refused", text: res.error || "The engine refused the unload." };
  // The engine says `unloaded: false` when there was no worker to unload; trust that over the status string.
  if (res.unloaded === false || res.status === "no_worker") return { tone: "refused", text: NOT_RUNNING };
  // Z-649: the worker has not acknowledged the unload. Nothing is reported as released, and the engine's own sentence
  // says which part is unconfirmed.
  if (res.status === "unload_pending") return { tone: "dispatched", text: res.message || NOT_CONFIRMED };
  if (res.status === "unload_dispatched") return { tone: "dispatched", text: NOT_CONFIRMED };
  // Z-649: the worker unloaded but the core was not released (left running, or respawned with a reason). That is
  // not a release, so it reads as a refusal with the engine's sentence (the tone set has no "partial" on purpose).
  if (res.status === "partial") return { tone: "refused", text: res.message || NOT_FULLY_RELEASED };
  // The studio's own fetch gave up before the engine answered (`dispatchUnloadGpu`): the unload may still finish.
  if (res.status === "client_timeout") return { tone: "dispatched", text: NO_ANSWER };
  if (res.status !== "unloaded") return { tone: "dispatched", text: "Unload sent." };
  // A revived core was not running and was started again: the engine's sentence says so, not a release count.
  if (res.core === "revived" && res.message) return { tone: "released", text: res.message };

  const seconds = finiteOrNull(res.unload_s);
  const before = finiteOrNull(res.vram_before_mb);
  const after = finiteOrNull(res.vram_after_mb);
  const what = res.family ? `${res.family} released` : "Resident pipeline released";
  const took = seconds === null ? "" : ` in ${seconds.toFixed(seconds < 1 ? 3 : 1)} s`;
  const vram = before !== null && after !== null ? `; VRAM ${mb(before)} \u2192 ${mb(after)} MB` : "";
  return { tone: "released", text: `${what}${took}${vram}.` };
}
