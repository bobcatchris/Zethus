/**
 * React bindings for the long-job readings in `lib/longJob.ts` (Z-341).
 *
 * Kept apart from the pure module so the arithmetic can be run by the probe without a renderer: everything that
 * decides a number lives in `longJob.ts`, and everything here only subscribes to the clock and to the store.
 */
import { useEffect, useState } from "react";
import {
  advanceJobProgress,
  JOB_PROGRESS_IDLE,
  stallAfter,
  type JobProgress,
  type JobSample,
  type StallReading,
} from "@/lib/longJob";
import { elapsedLabel, elapsedSeconds } from "@/lib/jobClock";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * The whole-job progress of one job, accumulated across its passes.
 *
 * Keyed by the shot's job so a new render starts at zero, and re-run whenever a packet changes the step: the
 * accumulation is stateful (it remembers the pass that ended), which is exactly what the wire does not carry.
 */
export function useJobProgress(jobKey: string | null, sample: JobSample | null): JobProgress {
  const [state, setState] = useState<JobProgress>(JOB_PROGRESS_IDLE);
  const status = sample?.status ?? null;
  const step = sample?.step ?? null;
  const totalSteps = sample?.totalSteps ?? null;
  const passNo = sample?.passNo ?? null;
  const phase = sample?.phase ?? null;

  useEffect(() => {
    setState((previous) =>
      advanceJobProgress(
        previous,
        jobKey,
        sample === null ? null : { status: sample.status, phase: sample.phase, passNo: sample.passNo, step: sample.step, totalSteps: sample.totalSteps }
      )
    );
    // the sample is rebuilt on every render; its own fields are the identity that matters
    // eslint-disable-next-line react-hooks/exhaustive-deps
  }, [jobKey, status, step, totalSteps, passNo, phase]);

  return state.jobKey === jobKey ? state : JOB_PROGRESS_IDLE;
}

/**
 * Whether the wire has gone quiet under a running job, re-read once a second.
 *
 * The interval only runs while a job does: a quiet Studio is not a stall, and a timer that ticks for nothing is a
 * timer that wakes the page for nothing. The clock is read from the store's `lastPacketAt`, so the sentence
 * appears on its own - nobody has to move the mouse for the Studio to notice.
 */
export function useStallReading(running: boolean, intervalMs = 1000): StallReading {
  const lastPacketAt = useZethusStore((s) => s.lastPacketAt);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!running) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [running, intervalMs]);

  return stallAfter(lastPacketAt, now, running);
}

/**
 * The elapsed reading for a running job, re-read once a second (Z-346).
 *
 * Same shape as the stall timer and for the same reason: the arithmetic is a subtraction against `Date.now()`, so
 * the only thing that has to happen once a second is the re-read. A timer that ticks while nothing renders is a
 * timer that wakes the page for nothing, so it only runs while a job does - a stopped clock is frozen by its own
 * `stoppedAtMs` and does not need a tick to stay still.
 */
export function useElapsedClock(
  running: boolean,
  intervalMs = 1000
): { label: string | null; elapsedS: number | null } {
  const clock = useZethusStore((s) => s.jobClock);
  const [now, setNow] = useState(() => Date.now());

  useEffect(() => {
    if (!running) return;
    setNow(Date.now());
    const timer = setInterval(() => setNow(Date.now()), intervalMs);
    return () => clearInterval(timer);
  }, [running, intervalMs]);

  return { label: elapsedLabel(clock, now), elapsedS: elapsedSeconds(clock, now) };
}
