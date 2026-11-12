/**
 * The sequential batch runner (Z-381): one shot at a time, the next only after the one before it has settled.
 *
 * The Studio runs one job at a time (the gateway's own lock answers a second submit with 409), so a batch is a
 * loop over the single-job door, not a second path beside it. This module is that loop and nothing else: it takes
 * `start` (dispatch one shot, answering whether it was accepted), `settled` (resolve when that shot finishes) and
 * returns what happened - how many shots were sent, where it stopped and in which words. The words themselves live
 * in `batchManifest.ts` so the strip, the store and the probe cannot disagree about them.
 *
 * A shot that is refused before it begins (the gateway's 409, a 422) stops the batch too: a manifest whose second
 * shot is illegal would otherwise spend the whole queue on refusals.
 */

import {
  batchDoneSentence,
  batchFailureStopSentence,
  batchGuardStopSentence,
  batchStopSentence,
  type BatchShot,
} from "@/lib/batchManifest";

/** What a settled shot reads as: it finished, it was stopped, or the guard stopped it. */
export type BatchSettlement =
  | { kind: "completed" }
  | { kind: "cancelled" }
  | { kind: "guard"; frames?: number | null }
  | { kind: "failed"; detail?: string | null };

export interface BatchOutcome {
  /** How many shots were started, in order (1..dispatched). */
  dispatched: number;
  /** True when every shot completed. */
  finished: boolean;
  /** The sentence the strip shows; null while the batch is still running and after a clean finish. */
  stopped: string | null;
  /** The shot that was in flight when the batch stopped (1-based), or null. */
  stoppedAt: number | null;
}

/** What the runner needs from the Studio: dispatch a shot, and wait for it to settle. */
export interface BatchPorts {
  /** Send one shot. `false` means the engine refused it before it began. */
  start: (shot: BatchShot, index: number) => Promise<boolean>;
  /** Resolve when the shot started at `index` has settled. */
  settled: (shot: BatchShot, index: number) => Promise<BatchSettlement>;
  /** Called before each dispatch and after each settlement, with the 1-based index in flight. */
  onShot?: (index: number, total: number) => void;
  /** Checked between shots: false ends the batch before the next one is started. */
  stillWanted?: () => boolean;
}

/**
 * Run `shots` in order. Returns after the first shot that does not complete, or after the last one.
 */
export async function runBatch(shots: readonly BatchShot[], ports: BatchPorts): Promise<BatchOutcome> {
  const total = shots.length;
  if (total === 0) return { dispatched: 0, finished: false, stopped: null, stoppedAt: null };

  for (let i = 0; i < total; i += 1) {
    const index = i + 1;
    if (ports.stillWanted && !ports.stillWanted()) {
      return { dispatched: i, finished: false, stopped: batchStopSentence(index, total), stoppedAt: index };
    }
    ports.onShot?.(index, total);
    const accepted = await ports.start(shots[i], index);
    if (!accepted) {
      return { dispatched: index, finished: false, stopped: null, stoppedAt: index };
    }
    const settlement = await ports.settled(shots[i], index);
    if (settlement.kind === "cancelled") {
      return { dispatched: index, finished: false, stopped: batchStopSentence(index, total), stoppedAt: index };
    }
    if (settlement.kind === "guard") {
      return {
        dispatched: index,
        finished: false,
        stopped: batchGuardStopSentence(index, total, settlement.frames),
        stoppedAt: index,
      };
    }
    if (settlement.kind === "failed") {
      return {
        dispatched: index,
        finished: false,
        stopped: batchFailureStopSentence(index, total, settlement.detail),
        stoppedAt: index,
      };
    }
  }
  return { dispatched: total, finished: true, stopped: null, stoppedAt: null };
}

/** The line a finished batch shows. `runBatch` leaves `stopped` null on a clean finish; this names it. */
export function batchOutcomeSentence(outcome: BatchOutcome, total: number): string | null {
  if (outcome.stopped !== null) return outcome.stopped;
  return outcome.finished ? batchDoneSentence(total) : null;
}
