// The live line under the Stop button: the step the engine is on, how long the job has been going and the time left, with a thin
// bar (owner msg-60/61: "consider showing steps in this panel as well"). Everything it prints is read from the same places the
// stage's own progress card reads - the telemetry store, the whole-job accumulator and the job clock - so the two cannot disagree.
import { counterLabel } from "@/lib/develop";
import { barFraction, clampStep, etaText, phaseLine, type JobSample } from "@/lib/longJob";
import { isRunningStatus } from "@/lib/telemetryPhase";
import { useElapsedClock, useJobProgress } from "@/lib/useLongJob";
import { useZethusStore } from "@/store/useZethusStore";

interface RunLineProps {
  /** The shot that is running: keys the whole-job accumulator, so a new render starts at zero. */
  itemId: string;
  /** What the shot itself last recorded, for the moment before the first packet of this job arrives. */
  step: number;
  totalSteps: number;
}

export function RunLine({ itemId, step: itemStep, totalSteps: itemTotal }: RunLineProps) {
  const telemetry = useZethusStore((s) => s.telemetry);
  const live = telemetry !== null && isRunningStatus(telemetry.status);
  const step = live ? telemetry.step : itemStep;
  const totalSteps = live ? telemetry.total_steps : itemTotal;
  const sample: JobSample | null = live
    ? { status: telemetry.status, phase: telemetry.phase, passNo: telemetry.pass_no, step, totalSteps }
    : totalSteps > 0
      ? { status: "denoising", step, totalSteps }
      : null;
  const progress = useJobProgress(itemId, sample);
  const clock = useElapsedClock(true);
  const percent = Math.min(100, barFraction(progress, true) * 100);
  const phase = phaseLine(progress, sample);

  // "Step 3 of 8" while it denoises; the engine's other phases name the work (loading the model, decoding, writing the file)
  const status = live ? telemetry.status : "denoising";
  const head =
    status === "denoising"
      ? totalSteps > 0
        ? `Step ${clampStep(step, totalSteps)} of ${totalSteps}`
        : "Starting"
      : counterLabel(status, step, totalSteps);
  const left = live
    ? etaText(telemetry.eta_s, telemetry.step_time_s, telemetry.step, telemetry.total_steps, progress.pass > 1)
    : "";

  return (
    <div className="runline-wrap" data-run-line>
      <div className="runline">
        <span>
          <span className="runstep">{head}</span>
          {phase !== null ? ` · ${phase}` : ""}
        </span>
        <span className="tabular-nums">
          {clock.label !== null ? clock.label : ""}
          {clock.label !== null && left !== "" ? " · " : ""}
          {left}
        </span>
      </div>
      <div
        className="runbar"
        role="progressbar"
        aria-label="Job progress"
        aria-valuemin={0}
        aria-valuemax={100}
        aria-valuenow={Math.round(percent)}
      >
        <i style={{ width: `${percent}%` }} />
      </div>
    </div>
  );
}
