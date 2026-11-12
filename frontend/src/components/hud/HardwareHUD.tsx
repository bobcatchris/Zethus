import {
  Activity,
  Cpu,
  Gauge as GaugeIcon,
  ShieldAlert,
  ShieldCheck,
  Thermometer,
  Zap,
} from "lucide-react";
import { useZethusStore, type ConnectionState } from "@/store/useZethusStore";
import { useEngineStore } from "@/store/useEngineStore";
import type { TelemetryPacket } from "@/types/zethus";
import { VramThermometer, vramZone } from "@/components/hud/VramThermometer";
import { TflopsGauge } from "@/components/hud/TflopsGauge";
import { cn, formatDuration } from "@/lib/utils";
import { barFraction, clampStep, etaText, phaseLine, type JobSample } from "@/lib/longJob";
import { useElapsedClock, useJobProgress } from "@/lib/useLongJob";
import { stepCacheControl } from "@/lib/stepCache";
import { useModelStore } from "@/store/useModelStore";

/**
 * Docked hardware telemetry console for the RX 7900 XTX (Navi 31 / gfx1100).
 * Surfaces the WDDM zero-spill guarantee (0.0 MB shared), the dedicated
 * VRAM thermometer, sustained TFLOP/s, CU occupancy, thermals, and the
 * iteration sparkline — all fed live from `/ws/live`.
 */


const CONNECTION_META: Record<ConnectionState, { label: string; dot: string; text: string }> = {
  open: { label: "LIVE", dot: "bg-telemetry-emerald animate-pulse", text: "text-[var(--hud-safe-text)]" },
  connecting: { label: "SYNC", dot: "bg-telemetry-amber animate-pulse", text: "text-[var(--hud-warning-text)]" },
  closed: { label: "OFFLINE", dot: "bg-muted-foreground/50", text: "text-muted-foreground" },
  error: { label: "FAULT", dot: "bg-telemetry-crimson animate-pulse", text: "text-[var(--hud-alarm-text)]" },
};

const STATUS_META: Record<TelemetryPacket["status"], { label: string; cls: string }> = {
  idle: { label: "IDLE", cls: "bg-secondary text-muted-foreground border-border" },
  loading: {
    label: "LOADING WEIGHTS",
    cls: "bg-[var(--hud-compute-bg)] text-[var(--hud-compute-text)] border-[var(--hud-compute-border)]",
  },
  enhancing: {
    label: "WRITING PROMPT",
    cls: "bg-[var(--hud-compute-bg)] text-[var(--hud-compute-text)] border-[var(--hud-compute-border)] animate-pulse-subtle",
  },
  // the native core's own phases (lib/telemetryPhase): each is named for what it does, never folded into
  // "DENOISING" - the text encode and the mux are not denoising, and the owner reads this badge to know
  // where a long job is
  encoding: {
    label: "ENCODING PROMPT",
    cls: "bg-[var(--hud-compute-bg)] text-[var(--hud-compute-text)] border-[var(--hud-compute-border)] animate-pulse-subtle",
  },
  denoising: {
    label: "DENOISING",
    cls: "bg-[var(--hud-compute-bg)] text-[var(--hud-compute-text)] border-[var(--hud-compute-border)] animate-pulse-subtle",
  },
  decoding_vae: {
    label: "VAE DECODE",
    cls: "bg-telemetry-violet/15 text-telemetry-violet border-telemetry-violet/40",
  },
  audio_decode: {
    label: "AUDIO DECODE",
    cls: "bg-telemetry-violet/15 text-telemetry-violet border-telemetry-violet/40",
  },
  exporting: {
    label: "WRITING THE FILE",
    cls: "bg-telemetry-violet/15 text-telemetry-violet border-telemetry-violet/40",
  },
  finalising: {
    label: "FINISHING",
    cls: "bg-telemetry-violet/15 text-telemetry-violet border-telemetry-violet/40",
  },
  complete: {
    label: "COMPLETE",
    cls: "bg-[var(--hud-safe-bg)] text-[var(--hud-safe-text)] border-[var(--hud-safe-border)]",
  },
  error: {
    label: "ERROR",
    cls: "bg-[var(--hud-alarm-bg)] text-[var(--hud-alarm-text)] border-[var(--hud-alarm-border)] animate-pulse",
  },
};

function tempClass(c: number): string {
  if (c > 90) return "text-telemetry-crimson";
  if (c > 75) return "text-telemetry-amber";
  return "text-[var(--hud-safe-text)]";
}

/** The WDDM Shared Memory Shield: strictly 0.0 MB, crimson pulse on any spill. */
function SharedMemoryBadge({ sharedMb }: { sharedMb: number }) {
  const spill = sharedMb > 0;
  return (
    <div
      className={cn(
        "flex items-center justify-center gap-2 rounded-md border px-2.5 py-1.5 font-mono text-[11px] font-semibold tracking-wide transition-colors",
        spill
          ? "animate-pulse border-[var(--hud-alarm-border)] bg-[var(--hud-alarm-bg)] text-[var(--hud-alarm-text)] shadow-neon-crimson"
          : "border-[var(--hud-safe-border)] bg-[var(--hud-safe-bg)] text-[var(--hud-safe-text)]"
      )}
      role="status"
      aria-live="polite"
    >
      {spill ? (
        <ShieldAlert className="h-4 w-4 shrink-0" />
      ) : (
        <ShieldCheck className="h-4 w-4 shrink-0" />
      )}
      {spill
        ? `${sharedMb.toFixed(1)} MB SHARED — WDDM SPILL DETECTED`
        : "0.0 MB SHARED (WDDM SAFE)"}
    </div>
  );
}

function ReadoutRow({
  icon: Icon,
  label,
  value,
  barPct,
  barClass,
  valueClass,
}: {
  icon: typeof Cpu;
  label: string;
  value: string;
  barPct: number;
  barClass: string;
  valueClass?: string;
}) {
  return (
    <div className="space-y-1">
      <div className="flex items-center justify-between">
        <span className="flex items-center gap-1.5 text-[10px] uppercase tracking-wider text-muted-foreground">
          <Icon className="h-3 w-3" />
          {label}
        </span>
        <span className={cn("font-mono text-xs font-semibold", valueClass)}>{value}</span>
      </div>
      <div className="h-1 overflow-hidden rounded-full bg-secondary">
        <div
          className={cn("h-full rounded-full transition-all duration-500", barClass)}
          style={{ width: `${Math.min(100, Math.max(0, barPct))}%` }}
        />
      </div>
    </div>
  );
}

function IterationSparkline({ data }: { data: number[] }) {
  if (data.length < 2) {
    return (
      <div className="flex h-7 items-center rounded border border-dashed border-border/70 px-2 font-mono text-[9px] text-muted-foreground">
        AWAITING STEP HISTORY
      </div>
    );
  }
  const w = 100;
  const h = 28;
  const max = Math.max(...data);
  const min = Math.min(...data);
  const range = Math.max(max - min, 0.0001);
  const points = data
    .map(
      (v, i) =>
        `${((i / (data.length - 1)) * w).toFixed(2)},${(h - 3 - ((v - min) / range) * (h - 7)).toFixed(2)}`
    )
    .join(" ");
  return (
    <svg
      viewBox={`0 0 ${w} ${h}`}
      preserveAspectRatio="none"
      className="h-7 w-full"
      aria-label="Iteration time sparkline (seconds per step)"
    >
      <polyline
        points={points}
        fill="none"
        stroke="#06b6d4"
        strokeWidth="1.5"
        vectorEffect="non-scaling-stroke"
        strokeLinejoin="round"
      />
    </svg>
  );
}

export function HardwareHUD({ className }: { className?: string }) {
  const connection = useZethusStore((s) => s.connection);
  const telemetry = useZethusStore((s) => s.telemetry);
  const stepTimes = useZethusStore((s) => s.stepTimes);
  const teacacheSkips = useZethusStore((s) => s.teacacheSkips);
  // The skip counter is only as real as the engine's step cache, and no family publishes one yet (Z-201): the
  // only writer of `teacache_skipped` today is the dev simulator in store/mockTelemetry.ts, so the badge is
  // gated on the same catalogue fact as the switch rather than on the count alone.
  const familyDefaults = useModelStore((s) => s.familyDefaults);
  const cacheControl = stepCacheControl(Object.values(familyDefaults).map((d) => d.stepCache));
  // The three gauges draw the engine store's readings (Z-055): one place that knows both wire names, so the
  // thermometer, the spill badge and the roofline cannot disagree about which packet they came from.
  const metrics = useEngineStore((s) => s.metrics);
  const hardware = useEngineStore((s) => s.settings?.hardware ?? null);

  const conn = CONNECTION_META[connection];
  const status = telemetry ? STATUS_META[telemetry.status] : null;
  const zone = vramZone(metrics.vram_allocated_mb);
  // The bar is the whole job, not the pass (Z-341): `step / total_steps` restarts at every pass on a two-stage
  // job, which is what held this bar at 100 % through stage 2. The hook accumulates the passes it has seen.
  const running =
    telemetry !== null &&
    (telemetry.status === "denoising" || telemetry.status === "loading" || telemetry.status === "decoding_vae");
  const jobSample: JobSample | null =
    telemetry !== null
      ? {
          status: telemetry.status,
          phase: telemetry.phase,
          passNo: telemetry.pass_no,
          step: telemetry.step,
          totalSteps: telemetry.total_steps,
        }
      : null;
  const jobProgress = useJobProgress(telemetry?.job_id ?? null, jobSample);
  const progressPct = barFraction(jobProgress, running) * 100;
  const jobPhase = phaseLine(jobProgress, jobSample);
  // How long the job has been going, beside the ETA (Z-346): the ETA is absent on the core route, and a 30-second
  // clip there is a bar with no time at all. The reading is the same one the stage's counter pill shows.
  const clock = useElapsedClock(running);
  const stepLabel = telemetry ? clampStep(telemetry.step, telemetry.total_steps) : 0;
  const avgStepTime =
    stepTimes.length > 0
      ? stepTimes.reduce((a, b) => a + b, 0) / stepTimes.length
      : 0;

  return (
    <div
      className={cn(
        "flex flex-col rounded-lg border border-border bg-card/80 backdrop-blur-sm",
        className
      )}
    >
      {/* Console header */}
      <div className="flex items-center justify-between border-b border-border/60 px-3 py-2.5">
        <div className="flex items-center gap-2">
          <span className="flex h-6 w-6 items-center justify-center rounded bg-secondary border border-border">
            <GaugeIcon className="h-3.5 w-3.5 text-primary" />
          </span>
          <div>
            <div className="text-[11px] font-semibold uppercase tracking-widest text-foreground">
              Hardware
            </div>
            <div className="font-mono text-[10px] text-muted-foreground">{hardware?.device ?? "Card not reported yet"}</div>
          </div>
        </div>
        <span
          className={cn(
            "flex items-center gap-1.5 rounded-full border border-border bg-secondary/60 px-2 py-0.5 font-mono text-[9px] font-semibold tracking-wider",
            conn.text
          )}
        >
          <span className={cn("h-1.5 w-1.5 rounded-full", conn.dot)} />
          {conn.label}
        </span>
      </div>

      {!telemetry ? (
        <div className="flex flex-1 flex-col items-center justify-center gap-2 px-6 py-10 text-center">
          <Activity className="h-6 w-6 text-muted-foreground/50" />
          <p className="text-xs font-medium text-muted-foreground">
            {connection === "open" ? "Awaiting telemetry packets" : "Telemetry offline"}
          </p>
          <p className="font-mono text-[10px] text-muted-foreground/70">
            ws endpoint: /ws/live
          </p>
        </div>
      ) : (
        <div
          className="flex flex-col gap-3.5 px-3 py-3"
          data-hud-metrics={`${metrics.vram_allocated_mb}|${metrics.vram_shared_mb}|${metrics.tflops}`}
        >
          {/* Dedicated VRAM thermometer */}
          <VramThermometer dedicatedMb={metrics.vram_allocated_mb} />

          {/* Shared Memory Shield */}
          <SharedMemoryBadge sharedMb={metrics.vram_shared_mb} />

          {/* Compute gauge + silicon readouts */}
          <div className="flex items-center gap-3">
            <TflopsGauge
              tflops={metrics.tflops}
              active={telemetry.status === "denoising"}
              className="shrink-0"
            />
            <div className="flex flex-1 flex-col gap-2.5">
              {status && (
                <span
                  className={cn(
                    "self-start rounded border px-1.5 py-0.5 font-mono text-[9px] font-semibold tracking-wider",
                    status.cls
                  )}
                >
                  {status.label}
                </span>
              )}
              {/* Z-479: nothing in backend/app, backend/engine/worker or native/core writes these two
                  fields (probe_studio_wire.py Finding F; only the dev simulator fills them), so an
                  unconditional readout printed 0 % and 0 C on every real job - a hole dressed as a
                  measurement. A field is drawn only when it carries a real reading, and the bar, the
                  value and its colour all live inside the guard so no zero can reach the screen.
                  probe_z479_hud_readouts.py gates this. */}
              {telemetry.cu_occupancy_pct != null && telemetry.cu_occupancy_pct > 0 && (
                <ReadoutRow
                  icon={Cpu}
                  label="CU Occupancy"
                  value={`${Math.round(telemetry.cu_occupancy_pct)}%`}
                  barPct={telemetry.cu_occupancy_pct}
                  barClass="bg-telemetry-cyan"
                />
              )}
              {telemetry.gpu_temp_c != null && telemetry.gpu_temp_c > 0 && (
                <ReadoutRow
                  icon={Thermometer}
                  label="GPU Temp"
                  value={`${telemetry.gpu_temp_c.toFixed(0)}°C`}
                  barPct={(telemetry.gpu_temp_c / 110) * 100}
                  barClass={cn(
                    telemetry.gpu_temp_c > 90
                      ? "bg-telemetry-crimson"
                      : telemetry.gpu_temp_c > 75
                        ? "bg-telemetry-amber"
                        : "bg-telemetry-emerald"
                  )}
                  valueClass={tempClass(telemetry.gpu_temp_c)}
                />
              )}
            </div>
          </div>

          {/* Job progress */}
          <div className="space-y-1.5 border-t border-border/60 pt-3">
            <div className="flex items-center justify-between font-mono text-[10px] text-muted-foreground">
              <span className="text-foreground">
                STEP {stepLabel}/{telemetry.total_steps || "—"}
                {jobPhase !== null ? ` · ${jobPhase}` : ""}
              </span>
              <span>
                {telemetry.step_time_s > 0
                  ? `${telemetry.step_time_s.toFixed(2)} s/it`
                  : "—"}
              </span>
              <span
                className="tabular-nums"
                data-job-elapsed={clock.elapsedS === null ? "" : String(Math.floor(clock.elapsedS))}
              >
                {clock.label !== null ? `${clock.label} · ` : ""}
                {etaText(
                  telemetry.eta_s,
                  telemetry.step_time_s,
                  telemetry.step,
                  telemetry.total_steps,
                  jobProgress.pass > 1
                )}
              </span>
            </div>
            <div className="h-1 overflow-hidden rounded-full bg-secondary">
              <div
                className="h-full rounded-full bg-telemetry-cyan transition-all duration-500"
                style={{ width: `${Math.min(100, progressPct)}%` }}
              />
            </div>
          </div>

          {/* Iteration sparkline */}
          <div className="space-y-1 border-t border-border/60 pt-2.5">
            <div className="flex items-center justify-between">
              <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
                Iteration Sparkline
              </span>
              <div className="flex items-center gap-1.5">
                {teacacheSkips > 0 && cacheControl.offered && (
                  <span className="rounded border border-telemetry-violet/40 bg-telemetry-violet/15 px-1.5 py-0.5 font-mono text-[9px] font-semibold text-telemetry-violet">
                    TEACACHE ×{teacacheSkips}
                  </span>
                )}
                <span className="font-mono text-[9px] text-muted-foreground">
                  {avgStepTime > 0 ? `AVG ${avgStepTime.toFixed(2)} s/it` : "s/it"}
                </span>
              </div>
            </div>
            <IterationSparkline data={stepTimes} />
          </div>

          {/* Footer: zone + job */}
          <div className="flex items-center justify-between border-t border-border/60 pt-2 font-mono text-[9px] text-muted-foreground">
            <span className="flex items-center gap-1">
              <Zap
                className={cn(
                  "h-3 w-3",
                  zone === "safe"
                    ? "text-telemetry-emerald"
                    : zone === "warning"
                      ? "text-telemetry-amber"
                      : "text-telemetry-crimson"
                )}
              />
              {telemetry.job_id || "no job"}
            </span>
            <span>/ws/live</span>
          </div>
        </div>
      )}
    </div>
  );
}

export default HardwareHUD;
