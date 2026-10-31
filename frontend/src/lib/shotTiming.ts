// What a shot's run cost, per phase and per step (Z-134).
//
// The worker reports a phase breakdown when a job ends (`prestage_ms`, `denoise_ms`, `vae_decode_ms`,
// `audio_vae_ms`, `mux_ms` - the same five the Phase 2 gate reads) and a per-step duration while it runs
// (`step_time_s` on every `step_progress`). Both were already on the wire and the Studio drew neither: a
// receipt said which engine ran a shot, never how long any part of it took, so "the first step pays the cold
// load" was folklore rather than something a receipt showed.
//
// The one figure that has to be defined rather than read is the step time. A raw mean over the steps is
// dominated by the first one (31.8 s against 12.0-12.7 s on the Phase 2 exit run), so "converged" here means:
// drop the first step, then take the median of the rest. The median, not the mean, because one stall (a
// texture upload, the desktop compositor) should not move the number the gate judges.
//
// No React and no store: the rules can be probed without a browser (`tools/ops/probe_attention_telemetry_ui.mjs`).

/** The five phases of a video job, in pipeline order, with the label the receipt prints. */
export const SHOT_PHASES = [
  { key: "prestage", label: "Prestage", wire: "prestage_ms" },
  { key: "denoise", label: "Denoise", wire: "denoise_ms" },
  { key: "vae", label: "VAE", wire: "vae_decode_ms" },
  { key: "audio", label: "Audio", wire: "audio_vae_ms" },
  { key: "mux", label: "Mux", wire: "mux_ms" },
] as const;

export type ShotPhaseKey = (typeof SHOT_PHASES)[number]["key"];

export interface ShotPhase {
  key: ShotPhaseKey;
  label: string;
  ms: number;
}

export interface ShotTiming {
  /** The phases the job reported, in pipeline order. Empty when it reported none. */
  phases: ShotPhase[];
  /** `total_ms` when the job reported it; the sum of the phases otherwise. Null when neither exists. */
  totalMs: number | null;
  /**
   * The job's measured wall clock: `timing.end_to_end_s`, which the runner stamps as
   * `round(t_end - t_dispatch, 2)` (`tools/ops/run_generation_test.py:576`), i.e. dispatch to the terminal
   * event. This is the only figure on the receipt that covers the whole job; `total_ms` covers the core.
   */
  jobWallMs: number | null;
  /** Dispatch to the core's first step (`first_step_after_dispatch_s`): the front no phase accounts for. */
  firstStepMs: number | null;
  /** Dispatch to the job's `job_started` event (`dispatch_to_started_s`). */
  dispatchToStartedMs: number | null;
  /** The converged step duration in seconds, or the job's own `step_time_s` when it reported only one. */
  stepSeconds: number | null;
  /** How `stepSeconds` was obtained, so a receipt never presents an average as a measurement. */
  stepSource: "reported" | "converged" | null;
  /** Steps the run took, when it said. */
  stepCount: number | null;
  /**
   * How many numeric samples the job's step history carried. Equal to `stepCount` when the history is one sample
   * per step; different when the emitter stamped a duration on events that are not diffusion steps (see
   * `stepHistoryNote`). Null when the job reported no history at all.
   */
  stepSamples: number | null;
}

function asRecord(value: unknown): Record<string, unknown> | null {
  return typeof value === "object" && value !== null && !Array.isArray(value)
    ? (value as Record<string, unknown>)
    : null;
}

function num(value: unknown): number | null {
  return typeof value === "number" && Number.isFinite(value) ? value : null;
}

/**
 * The converged step time from a run's per-step history, in seconds.
 *
 * The first sample is dropped when there is more than one: it carries the cold load (weights staged, kernels
 * built), which is a cost the run pays once and not what "s/step" means to anyone reading it. The median of
 * what is left is returned, so a single stalled step does not move the figure.
 */
export function convergedStepSeconds(times: readonly number[]): number | null {
  const clean = times.filter((t) => Number.isFinite(t) && t > 0);
  if (clean.length === 0) return null;
  const steady = clean.length > 1 ? clean.slice(1) : clean;
  const sorted = [...steady].sort((a, b) => a - b);
  const mid = Math.floor(sorted.length / 2);
  const median = sorted.length % 2 === 1 ? sorted[mid] : (sorted[mid - 1] + sorted[mid]) / 2;
  return Math.round(median * 100) / 100;
}

/** The step durations a job reported, as numbers (an array of numbers, or of numeric strings). */
export function stepTimesOf(source: unknown): number[] {
  const wire = asRecord(source);
  if (wire === null) return [];
  const raw = wire.step_times_s ?? asRecord(wire.timing)?.step_times_s ?? asRecord(wire.result)?.step_times_s;
  if (!Array.isArray(raw)) return [];
  return raw.map((v) => (typeof v === "string" ? Number(v) : v)).filter((v): v is number => num(v) !== null);
}

/**
 * Read one job object's timing: a terminal event (`{timing, result}`), a job record from
 * `GET /api/v1/jobs/<id>`, or a flat result. Null when it carries no phase and no step figure - a still, a
 * cancelled job and an older gateway all land there, and the receipt then shows no timing at all.
 */
export function readShotTiming(source: unknown): ShotTiming | null {
  const wire = asRecord(source);
  if (wire === null) return null;
  const timing = asRecord(wire.timing) ?? asRecord(asRecord(wire.result)?.timing) ?? {};
  const result = asRecord(wire.result) ?? {};
  const pickMs = (key: string): number | null => {
    const candidates = [timing[key], wire[key], result[key]];
    for (const candidate of candidates) {
      const value = num(candidate);
      if (value !== null && value >= 0) return value;
    }
    return null;
  };

  const phases: ShotPhase[] = [];
  for (const phase of SHOT_PHASES) {
    const ms = pickMs(phase.wire);
    if (ms !== null) phases.push({ key: phase.key, label: phase.label, ms });
  }

  const reportedTotal = pickMs("total_ms");
  const totalMs = reportedTotal ?? (phases.length > 0 ? phases.reduce((sum, p) => sum + p.ms, 0) : null);

  // the job's own clock, in seconds on the wire and in milliseconds here like every other figure (Z-171)
  const pickS = (key: string): number | null => {
    const candidates = [timing[key], wire[key], result[key]];
    for (const candidate of candidates) {
      const value = num(candidate);
      if (value !== null && value >= 0) return Math.round(value * 1000);
    }
    return null;
  };
  const jobWallMs = pickS("end_to_end_s");
  const firstStepMs = pickS("first_step_after_dispatch_s");
  const dispatchToStartedMs = pickS("dispatch_to_started_s");

  // the converged figure wins when the history is there; a single reported step is still a measurement
  const times = stepTimesOf(wire);
  const declared = num(timing.steps) ?? num(result.steps);
  const stepCount = declared !== null && declared > 0 ? declared : times.length > 0 ? times.length : null;
  // A history is only a per-step history when it has one sample per step. On the legacy worker path the emitter
  // stamps `step_time_s` on every `step_progress`, the text-encode and VAE-decode chunks included
  // (engine_bridge.py:1916), so a 4-step wan22 run arrives as 14 samples and a median of that tail is a median of
  // phase chunks. The H3/ltx25 path leaves those entries null and this guard never fires for it. Where the two
  // disagree the receipt prints no per-step figure rather than a diluted one - the same rule as a missing phase.
  const historyIsPerStep = stepCount === null || times.length === stepCount;
  const converged = historyIsPerStep ? convergedStepSeconds(times) : null;
  const single = num(timing.step_time_s) ?? num(wire.step_time_s) ?? num(result.step_time_s);
  const stepSeconds = converged ?? (historyIsPerStep ? single : null);
  const stepSource: ShotTiming["stepSource"] =
    converged !== null ? "converged" : stepSeconds !== null ? "reported" : null;

  // A history that was read but refused a figure is still worth returning: the receipt draws the reason for it.
  // Only a job with nothing to say at all (a still, a cancelled run, an older gateway) reads as null.
  if (phases.length === 0 && stepSeconds === null && times.length === 0) return null;
  return {
    phases,
    totalMs,
    jobWallMs,
    firstStepMs,
    dispatchToStartedMs,
    stepSeconds,
    stepSource,
    stepCount,
    stepSamples: times.length > 0 ? times.length : null,
  };
}

/**
 * A running job's timing: the stored phases (if the job reported any) plus the converged figure from the live
 * step history. Null when there is neither - a shot that has reported nothing yet shows no timing line.
 */
export function withLiveSteps(timing: ShotTiming | null, stepTimes: readonly number[]): ShotTiming | null {
  const converged = convergedStepSeconds(stepTimes);
  if (converged === null) return timing;
  const base: ShotTiming = timing ?? {
    phases: [],
    totalMs: null,
    jobWallMs: null,
    firstStepMs: null,
    dispatchToStartedMs: null,
    stepSeconds: null,
    stepSource: null,
    stepCount: null,
    stepSamples: null,
  };
  // The live history is one sample per step it has seen, so its own length is the honest denominator here; the
  // job's declared count is only known when it ends.
  return {
    ...base,
    stepSeconds: converged,
    stepSource: "converged",
    stepCount: stepTimes.length,
    stepSamples: stepTimes.length,
  };
}

/**
 * Where the run's wall clock goes, and which phases fall outside the figure the job called "end to end".
 *
 * The phases do not overlap - they run one after another, prestage then denoise then the post-stage. What
 * happens on a native H3 job is that the total is stamped when the core finishes: `h3_pipeline.cpp` takes
 * `total_ms` across the core call and `ipc_engine.cpp` publishes that same number as `phase_ms.end_to_end`,
 * *before* the Python post-stage decodes the latent. On the Phase 3 exit receipt the end-to-end reads 87.79 s
 * while the VAE decode (5.36 s), the audio VAE (0.90 s) and the mux (0.63 s) run after it: the five phases sum
 * to 93.47 s, 6.88 s more than the total, and a bar drawn against the total would exceed 100%.
 *
 * The post-stage is only half of it. That same receipt reports `timing.end_to_end_s` = 133.14 s, stamped by the
 * runner from dispatch to the terminal event, and `first_step_after_dispatch_s` = 34.1 s: the job spent 34 s
 * before the core's first step, which no phase covers. So the derived figure (total + post-stage, 94.67 s) is
 * the core's clock plus the tail, not what the job cost - reading only `total_ms` understated this run by 29%
 * (Z-171; Z-150 read it as 94.67 s and called it the job's cost, which is what this rule replaces).
 *
 * Two figures, in order of authority:
 *
 *   1. the job's own clock, `end_to_end_s`, when the receipt carries one. It is a measurement, not a sum.
 *   2. otherwise the derived one: the phases are in pipeline order, so the leading ones that fit inside the
 *      total are the ones it covers and the first one that does not fit (with everything after it) ran outside
 *      it. The wall is the total plus those.
 *
 * A derived figure is never allowed to shrink below what the phases prove, so a stale or rounded
 * `end_to_end_s` cannot hide the post-stage. `beforeMs` is what is left over: the front of the job, which the
 * receipt's `first_step_after_dispatch_s` names when it has it.
 */
export interface ShotWall {
  /** The whole job: the measured clock when there is one, else the total plus the phases after it. */
  wallMs: number | null;
  /** The phases that fall outside the total, in pipeline order. Empty when the phases partition it. */
  outside: ShotPhase[];
  /** What those phases cost together. */
  outsideMs: number;
  /** The part of the wall no phase and no post-stage figure accounts for (the front of the job). */
  beforeMs: number;
  /** True when `wallMs` is the job's own measured clock rather than a sum of phase figures. */
  measured: boolean;
}

export function phaseWall(timing: ShotTiming): ShotWall {
  const sum = timing.phases.reduce((acc, phase) => acc + phase.ms, 0);
  if (timing.phases.length === 0) {
    return { wallMs: timing.jobWallMs ?? timing.totalMs, outside: [], outsideMs: 0, beforeMs: 0, measured: false };
  }
  const total = timing.totalMs;
  let outside: ShotPhase[] = [];
  let outsideMs = 0;
  if (total !== null && sum > total) {
    let inside = 0;
    for (const phase of timing.phases) {
      if (outside.length === 0 && inside + phase.ms <= total) {
        inside += phase.ms;
        continue;
      }
      outside.push(phase);
      outsideMs += phase.ms;
    }
  }
  const derived = total === null ? sum : total + outsideMs;
  const measured = timing.jobWallMs !== null && timing.jobWallMs > derived;
  const wallMs = measured ? timing.jobWallMs : derived;
  return { wallMs, outside, outsideMs, beforeMs: wallMs === null ? 0 : Math.max(0, wallMs - derived), measured };
}

/**
 * What the total row is allowed to call itself. A sum is not a clock.
 *
 * `phaseWall` returns a measured clock only when the receipt carries `end_to_end_s`; otherwise the figure is the
 * core's total plus whatever ran after the stamp, and the front of the job (dispatch to the core's first work) is
 * in neither. That figure was labelled "Wall clock" whenever the post-stage fell outside the total, which called a
 * 94.67 s sum a 133.14 s job's clock on the Z-147 exit run and a 31.00 s sum a 68.25 s job's clock on the Z-112
 * 190519 run - the false claim the Z-171 rule exists to remove, left in place one level down.
 *
 * And the wire cannot close it by itself: `end_to_end_s` is the offline runner's field (`run_generation_test.py:892`)
 * and no backend file stamps it, so on every job the Studio actually runs this row is derived. It says what it is.
 */
export function wallLabel(wall: ShotWall): string {
  if (wall.wallMs === null) return "";
  if (wall.measured) return "Wall clock";
  return wall.outside.length > 0 ? "Core + post-stage" : "Core clock";
}

/** The line under a derived total: where the figure starts, so nobody reads it as the job's clock. */
export function wallSourceNote(wall: ShotWall): string | null {
  if (wall.wallMs === null || wall.measured) return null;
  return "this starts at the core: the job's own clock (dispatch to the terminal event) is not on this receipt";
}

/** The denominator for the phase bars: the whole job, so no bar claims more than the run cost. */
export function phaseBasisMs(timing: ShotTiming): number | null {
  return phaseWall(timing).wallMs;
}

/** A phase's share of the run, 0..1; 0 when the total is unknown. */export function phaseShare(phase: ShotPhase, totalMs: number | null): number {
  if (totalMs === null || totalMs <= 0) return 0;
  return Math.min(1, Math.max(0, phase.ms / totalMs));
}

/** "14.3 s", "1.64 s", "448 ms": seconds above one, milliseconds below, so no row reads "0.0 s". */
export function formatMs(ms: number): string {
  if (!Number.isFinite(ms) || ms < 0) return "-";
  if (ms < 1000) return `${Math.round(ms)} ms`;
  return `${(ms / 1000).toFixed(ms < 10000 ? 2 : 1)} s`;
}

/** "12.05 s/step": the converged figure with the unit the HUD uses. */
export function formatStepSeconds(seconds: number): string {
  return `${seconds.toFixed(2)} s/step`;
}

/**
 * Why a receipt has no per-step figure: the job's history carried a different number of samples than the steps it
 * declared, so the samples are not one-per-step and no median of them means "s/step". Null when there is nothing
 * to explain (a matching history, or no history at all).
 *
 * The case this exists for: the legacy worker path stamps `step_time_s` on every `step_progress` event, the
 * text-encode and VAE-decode chunks included, so the Z-247 wan22 run reports 14 samples for 4 steps and the four
 * denoise entries are 11.47 / 6.77 / 6.33 / 5.53 s while the panel's median of the tail would have printed 3.34 s.
 */
export function stepHistoryNote(timing: ShotTiming): string | null {
  if (timing.stepSeconds !== null) return null;
  const samples = timing.stepSamples;
  const steps = timing.stepCount;
  if (samples === null || steps === null || samples === steps) return null;
  return `${samples} step samples for a ${steps}-step run: the history carries the encode and decode chunks too, so no per-step figure is read from it`;
}

/**
 * The receipt's headline: the converged step time and the line under it. The caption says how the figure was
 * obtained, because "converged" and "one reported step" are not the same claim.
 */
export function stepReadout(timing: ShotTiming): { value: string; caption: string } | null {
  if (timing.stepSeconds === null) return null;
  const value = formatStepSeconds(timing.stepSeconds);
  const total = timing.stepCount !== null && timing.stepCount > 0 ? timing.stepCount : null;
  // The median is taken over the steps that remain after the cold one is dropped, so the caption counts those -
  // "median of the last 7" for an eight-step run, not "of the last 8" with one of them unused.
  const used = total !== null ? Math.max(1, total - 1) : null;
  const caption =
    timing.stepSource === "converged"
      ? used !== null
        ? `median of the last ${used} of ${total} steps (the first step's cold load is left out)`
        : "median of the steps after the cold one (the first step's cold load is left out)"
      : `the one step time${total !== null ? ` ${total} steps` : " the run"} reported`;
  return { value, caption };
}

/** The attention backends a receipt can name; anything else is shown as the wire sent it. */
const ATTENTION_LABELS: Record<string, string> = {
  auto: "Auto",
  veda: "Veda",
  vsa: "VSA",
  flash: "Flash",
  sage: "Sage",
  sdpa: "SDPA",
};

export interface AttentionBadge {
  /** The backend's id, for the badge's own styling ("veda", "flash"). */
  mode: string;
  /** "Veda", "Flash", "SDPA": what the badge prints. */
  label: string;
}

/**
 * The badge for `attention_resolved` (Z-132): the backend the family really used, which is the worker's own
 * resolution and not the panel's setting. Null when the job never said - a badge is a claim, and a shot whose
 * gateway predates the field has nothing to claim.
 */
export function attentionBadge(resolved: string | null | undefined): AttentionBadge | null {
  if (typeof resolved !== "string") return null;
  const mode = resolved.trim().toLowerCase();
  if (mode === "") return null;
  return { mode, label: ATTENTION_LABELS[mode] ?? resolved.trim() };
}

/**
 * The backend that really ran, lowercased.
 *
 * Three sources, in order of authority: the gateway's `attention_resolved` stamp on the terminal event, then the
 * core's own `attention.ran` in the result (the H3 session receipts carry it: `{requested, ran, kernel, ...}`),
 * then a bare `attention` string. `ran` is a fact about the run, not a setting - which is exactly what the
 * badge claims - so it is read; `requested` never is, because that is only what the studio asked for.
 */
export function readAttentionResolved(source: unknown): string | null {
  const wire = asRecord(source);
  if (wire === null) return null;
  const result = asRecord(wire.result) ?? {};
  const fromBlock = (value: unknown): string | null => {
    const block = asRecord(value);
    const ran = block?.ran;
    return typeof ran === "string" && ran.trim() !== "" ? ran.trim().toLowerCase() : null;
  };
  const candidates = [
    wire.attention_resolved,
    result.attention_resolved,
    fromBlock(result.attention),
    fromBlock(wire.attention),
    wire.attention,
    result.attention,
  ];
  for (const raw of candidates) {
    if (typeof raw !== "string" || raw.trim() === "") continue;
    const mode = raw.trim().toLowerCase();
    // "auto" is the question, not an answer: the gateway stamps `attention_resolved` with the mode the studio
    // asked for when the core resolved it per clip, and the Phase 3 exit receipt carries `attention_resolved:
    // "auto"` beside `attention.ran: "flash"`. A badge reading "Auto" would hide the only fact the badge exists
    // to state, so a concrete backend further down the list wins.
    if (mode === "auto") continue;
    return mode;
  }
  return null;
}

/**
 * Why `auto` chose what it chose (Z-126's `attention.auto_reason` + `auto_budget_tiles`).
 *
 * The native core's `auto` is dense Flash at every length until a visual-quality gate approves the sparse path
 * (`VedaOptions::auto_min_budget_tiles` is infinity by default, d15edd7), so it declines every job and says so.
 * The badge then reads "Flash" while the panel said "Auto", which looks like a bug unless the receipt says why.
 * This is that line: the core's own sentence, not a paraphrase. Null when the job never explained itself (an
 * older gateway, or a run that named a backend outright).
 */
export interface AttentionNote {
  /** What the job asked for ("auto"). */
  requested: string | null;
  /** What ran ("flash"). */
  ran: string | null;
  /** Key tiles the sparse budget kept per video query tile, when the core reported it. */
  budgetTiles: number | null;
  /** The core's own words for declining the sparse path. */
  reason: string | null;
}

export function readAttentionNote(source: unknown): AttentionNote | null {
  const wire = asRecord(source);
  if (wire === null) return null;
  const result = asRecord(wire.result) ?? {};
  const block = asRecord(result.attention) ?? asRecord(wire.attention);
  if (block === null) return null;
  const text = (value: unknown): string | null =>
    typeof value === "string" && value.trim() !== "" ? value.trim() : null;
  const reason = text(block.auto_reason);
  const budgetTiles = typeof block.auto_budget_tiles === "number" && Number.isFinite(block.auto_budget_tiles)
    ? block.auto_budget_tiles
    : null;
  if (reason === null && budgetTiles === null) return null;
  return {
    requested: text(block.requested)?.toLowerCase() ?? null,
    ran: text(block.ran)?.toLowerCase() ?? null,
    budgetTiles,
    reason,
  };
}
