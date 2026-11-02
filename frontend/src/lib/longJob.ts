/**
 * What a long job looks like from the Studio's side (Z-341).
 *
 * Three things the Studio got wrong on a 30-second clip, all of them from trusting one packet at a time:
 *
 * 1. **A silent socket was invisible.** The store keeps the last packet forever, so a render whose wire died
 *    kept its last "denoising" reading and the Studio said "generating" with nothing moving. `stallAfter` turns
 *    silence into a sentence after `STALL_AFTER_S` seconds.
 * 2. **The counter could read above its total** ("Step 11/8"): `step` is a per-phase counter and the wire's
 *    `total_steps` is per phase too, so a packet can carry a step larger than the total the Studio kept.
 *    `clampStep` is applied wherever a fraction is drawn.
 * 3. **The bar sat at 100 % for the whole second stage.** `step / total_steps` restarts at every phase boundary
 *    (`engine_bridge.py:1917-1920`, read by ZCode-1 for Z-342), so pass 1 finishes at 8/8 = 100 % and pass 2 then
 *    reports 1/3. `advanceJobProgress` accumulates the passes it has seen into one whole-job fraction, so the bar
 *    grows instead of restarting, and it is held below 100 % while the job runs.
 *
 * Pure, no React, no store: the probe drives these directly (`tools/ops/probe_long_job.mjs`).
 */

/**
 * Seconds of wire silence before the Studio says so.
 *
 * The worker emits a `vram` sample at 1 Hz for the whole job (`useZethusStore.ingestEvent` relies on that
 * cadence), and the slowest real gap between two `step_progress` packets is one stage-2 step - about 66 s at
 * 481 frames, longer at 721. So silence is measured against the 1 Hz heartbeat, not the step: 20 s is twenty
 * missed samples, which no healthy socket produces, and it is a fifth of the shortest real step, so a slow step
 * can never be mistaken for a dead wire.
 */
export const STALL_AFTER_S = 20;

/** While a job runs the bar is never drawn at 100 %: 100 % is what "finished" means, and this job is not. */
export const RUNNING_BAR_CEILING = 0.99;

function finite(value: number): boolean {
  return typeof value === "number" && Number.isFinite(value);
}

/**
 * A step count that cannot exceed its total.
 *
 * `totalSteps <= 0` means the wire named no total, and then there is nothing to clamp against - a 0 would
 * invent "Step 0/0" where the Studio used to print a bare "Step".
 */
export function clampStep(step: number, totalSteps: number): number {
  const value = finite(step) && step > 0 ? Math.floor(step) : 0;
  if (!finite(totalSteps) || totalSteps <= 0) return value;
  return Math.min(value, Math.floor(totalSteps));
}

/** One denoising reading, as the wire carries it (`phase` and `pass_no` are on every `step_progress`). */
export interface JobSample {
  status: string;
  /** `phase` - the pipeline's own name for the pass ("Denoising", "Stage 2", ...). */
  phase?: string;
  /** `pass_no` - 1-based pass index; the second stage of a two-stage model is pass 2. */
  passNo?: number;
  step: number;
  totalSteps: number;
}

export interface JobProgress {
  /** The job the reading belongs to; null while nothing renders. */
  jobKey: string | null;
  /** Steps completed in the passes that have already finished. */
  doneSteps: number;
  /** How many steps the pass running now announced (0 when it announced none). */
  passTotal: number;
  /** The pass running now, 1-based. */
  pass: number;
  /** The last step seen in this pass, for telling a restart from a repeat. */
  lastStep: number;
  /** The whole job so far, as a share of every step announced so far. */
  fraction: number;
}

export const JOB_PROGRESS_IDLE: JobProgress = {
  jobKey: null,
  doneSteps: 0,
  passTotal: 0,
  pass: 1,
  lastStep: 0,
  fraction: 0,
};

/**
 * The next whole-job reading.
 *
 * Only denoising steps move it: loading counts text-encoder layers, decoding counts VAE tiles, and neither says
 * how much of the picture is left. A new pass is recognised by its `pass_no` when the wire sends one, and by a
 * counter that restarted when it does not; the pass that just ended contributes its own total to `doneSteps`,
 * which is what keeps the bar from falling back to a third of itself.
 */
export function advanceJobProgress(
  state: JobProgress,
  jobKey: string | null,
  sample: JobSample | null
): JobProgress {
  if (jobKey === null) {
    return state.jobKey === null && state.fraction === 0 ? state : JOB_PROGRESS_IDLE;
  }
  if (sample === null || sample.status !== "denoising") {
    return state.jobKey === jobKey ? state : { ...JOB_PROGRESS_IDLE, jobKey };
  }
  const step = clampStep(sample.step, sample.totalSteps);
  const total = finite(sample.totalSteps) && sample.totalSteps > 0 ? Math.floor(sample.totalSteps) : 0;
  if (step === 0 && total === 0) return state.jobKey === jobKey ? state : { ...JOB_PROGRESS_IDLE, jobKey };

  const current: JobProgress =
    state.jobKey === jobKey ? state : { ...JOB_PROGRESS_IDLE, jobKey };

  const announcedPass = finite(sample.passNo ?? NaN) && (sample.passNo ?? 0) > 0 ? Math.floor(sample.passNo!) : 0;
  const restarted = current.lastStep > 0 && step < current.lastStep;
  const totalChanged = total > 0 && current.passTotal > 0 && total !== current.passTotal;
  // A new pass means a counter that restarted under a new name - not merely a new name. The native core reports
  // the whole job on one counter (`total_steps` 11, `step` 0..11 across both stages, ZCode-1's Z-342 addendum),
  // so a `pass_no` that advances while the step keeps climbing is the same pass seen from further on; treating it
  // as a new one would add 11 to the denominator and read 19/22.
  const newPass =
    announcedPass > 0
      ? announcedPass > current.pass && (restarted || totalChanged)
      : restarted;

  const doneSteps = newPass ? current.doneSteps + (current.passTotal > 0 ? current.passTotal : current.lastStep) : current.doneSteps;
  const pass = newPass ? (announcedPass > 0 ? announcedPass : current.pass + 1) : current.pass;
  const passTotal = total > 0 ? total : newPass ? 0 : current.passTotal;
  const lastStep = newPass ? step : Math.max(current.lastStep, step);

  const denominator = doneSteps + passTotal;
  const fraction = denominator > 0 ? Math.min(1, Math.max(0, (doneSteps + step) / denominator)) : current.fraction;
  // A repeat packet must not move the bar backwards; a new pass legitimately grows the denominator, and the bar
  // is allowed to fall then - that drop is the boundary, and the phase line beside it names it.
  const shown = newPass ? fraction : Math.max(current.fraction, fraction);

  return { jobKey, doneSteps, passTotal, pass, lastStep, fraction: shown };
}

/** The bar's width. Held below 100 % while the job runs: only a finished job is finished. */
export function barFraction(progress: JobProgress, running: boolean): number {
  const value = Math.min(1, Math.max(0, progress.fraction));
  return running ? Math.min(RUNNING_BAR_CEILING, value) : value;
}

/**
 * The words for the pass the counter belongs to: "Pass 2 of 2 · step 1/3" while a second pass runs, and nothing
 * for a single-pass job, where the counter already says everything.
 */
export function phaseLine(progress: JobProgress, sample: JobSample | null): string | null {
  if (progress.pass <= 1) return null;
  const phase = sample?.phase?.trim();
  const name = phase && phase !== "" ? phase : `Pass ${progress.pass}`;
  const counted =
    progress.passTotal > 0 ? `step ${clampStep(progress.lastStep, progress.passTotal)}/${progress.passTotal}` : null;
  return counted ? `${name} · ${counted}` : name;
}

/**
 * The ETA, and what it is an ETA *of*.
 *
 * The wire's `eta_s` is computed inside the pass that is running, so on a two-stage job it is the time left in
 * *this* pass, not the job - the Studio used to print it as if it were the job's. When the wire sends no ETA
 * (0 or absent) the remaining steps times the last step's own duration is used, and when even that is unknown
 * the text says so instead of printing a dash that looks like a reading.
 */
export function etaText(
  etaS: number,
  stepTimeS: number,
  step: number,
  totalSteps: number,
  multiPass: boolean
): string {
  const suffix = multiPass ? " (this pass)" : "";
  if (finite(etaS) && etaS > 0) return `ETA ${formatSeconds(etaS)}${suffix}`;
  const counted = clampStep(step, totalSteps);
  if (finite(stepTimeS) && stepTimeS > 0 && totalSteps > counted) {
    return `ETA ${formatSeconds((totalSteps - counted) * stepTimeS)}${suffix}`;
  }
  return multiPass ? "ETA — this pass" : "ETA —";
}

/** "1:06" / "12:05" / "1:02:03" - a duration the way a clock reads it. */
export function formatSeconds(totalS: number): string {
  const value = finite(totalS) && totalS > 0 ? Math.round(totalS) : 0;
  const hours = Math.floor(value / 3600);
  const minutes = Math.floor((value % 3600) / 60);
  const seconds = value % 60;
  if (hours > 0) return `${hours}:${String(minutes).padStart(2, "0")}:${String(seconds).padStart(2, "0")}`;
  return `${minutes}:${String(seconds).padStart(2, "0")}`;
}

export interface StallReading {
  stalled: boolean;
  /** Seconds since the last packet of any kind; 0 when the wire has never spoken. */
  silentS: number;
  /** The sentence the shot carries while the wire is silent; null when it is not. */
  sentence: string | null;
}

/**
 * Whether the wire has gone quiet under a running job, and what to say about it.
 *
 * `lastPacketAtMs` is the store's stamp on the last packet of any kind (a `vram` sample counts: it is the
 * heartbeat). A job that is not running cannot stall - silence there is a quiet Studio, not a broken render.
 */
export function stallAfter(
  lastPacketAtMs: number | null,
  nowMs: number,
  running: boolean,
  thresholdS: number = STALL_AFTER_S
): StallReading {
  if (!running || lastPacketAtMs === null || !finite(lastPacketAtMs) || !finite(nowMs)) {
    return { stalled: false, silentS: 0, sentence: null };
  }
  const silentS = Math.max(0, (nowMs - lastPacketAtMs) / 1000);
  if (silentS < thresholdS) return { stalled: false, silentS, sentence: null };
  const rounded = Math.floor(silentS);
  return {
    stalled: true,
    silentS,
    sentence:
      `No telemetry for ${rounded} s - this render may have stopped. ` +
      `The engine has not reported a step since; the shot will not finish on its own.`,
  };
}
