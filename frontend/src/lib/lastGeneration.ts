// Z-650: the status box beside Unload GPU shows the last completed generation's duration.
//
// The number is the worker's own span for the job (`wall_s` on the `job_completed` event: time.perf_counter() from the
// job's start to its terminal emit, `backend/app/engine/worker.py`). It is not a clock the Studio runs, so the box
// reports what the job itself measured. A failed job is not a completed generation and does not replace the last one.

/** The box's sentence. `seconds` is the last completed job's own span, or null when none has completed this session. */
export function lastGenerationText(seconds: number | null | undefined): string {
  if (seconds === null || seconds === undefined || !Number.isFinite(seconds) || seconds < 0) {
    return "Last generation: none yet";
  }
  // one decimal from a second up, three below it, the same rule the unload sentence uses for its own seconds
  const shown = seconds < 1 ? seconds.toFixed(3) : seconds.toFixed(1);
  return `Last generation: ${shown} s`;
}
