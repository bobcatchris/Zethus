import { cn } from "@/lib/utils";

/**
 * Sustained compute radial gauge, calibrated to the Navi 31 physical
 * ceiling: 6144 SPs × 4 ops/clk × 2.526 GHz = 124.2 TFLOP/s peak.
 * Steady-state diffusion must hold 103–106 TFLOP/s (≥83% of peak), marked
 * with an emerald target tick on the arc.
 */

export const NAVI31_PEAK_TFLOPS = 124.2;
export const SUSTAINED_TARGET_TFLOPS = 103;

// 270° speedometer arc: opens at the bottom (gap from 135° to 225°).
const CX = 64;
const CY = 64;
const R = 50;
const START_DEG = 225;
const SWEEP_DEG = 270;

const polar = (r: number, deg: number) => {
  const a = ((deg - 90) * Math.PI) / 180;
  return { x: CX + r * Math.cos(a), y: CY + r * Math.sin(a) };
};

const ARC_START = polar(R, START_DEG);
const ARC_END = polar(R, START_DEG + SWEEP_DEG);
const ARC_PATH = `M ${ARC_START.x.toFixed(2)} ${ARC_START.y.toFixed(2)} A ${R} ${R} 0 1 1 ${ARC_END.x.toFixed(2)} ${ARC_END.y.toFixed(2)}`;

const tickAt = (f: number, rInner: number, rOuter: number) => {
  const deg = START_DEG + f * SWEEP_DEG;
  const inner = polar(rInner, deg);
  const outer = polar(rOuter, deg);
  return {
    x1: inner.x.toFixed(2),
    y1: inner.y.toFixed(2),
    x2: outer.x.toFixed(2),
    y2: outer.y.toFixed(2),
  };
};

interface TflopsGaugeProps {
  tflops: number;
  /** True while dense GEMM compute (denoising) is active. */
  active?: boolean;
  peak?: number;
  sustainedTarget?: number;
  className?: string;
}

export function TflopsGauge({
  tflops,
  active = false,
  peak = NAVI31_PEAK_TFLOPS,
  sustainedTarget = SUSTAINED_TARGET_TFLOPS,
  className,
}: TflopsGaugeProps) {
  const ratio = Math.min(1, Math.max(0, tflops / peak));
  const pct = ratio * 100;
  const belowTarget = active && tflops > 0 && tflops < sustainedTarget;

  const valueColor = belowTarget
    ? "#f59e0b"
    : ratio > 0
      ? "#06b6d4"
      : "#94a3b8";
  const glow =
    active && !belowTarget
      ? { filter: "drop-shadow(0 0 5px rgba(6, 182, 212, 0.6))" }
      : undefined;

  return (
    <div className={cn("flex flex-col items-center", className)}>
      <svg viewBox="0 0 128 128" className="h-32 w-32">
        {/* Track */}
        <path
          d={ARC_PATH}
          fill="none"
          stroke="currentColor"
          className="text-secondary"
          strokeWidth="6"
          strokeLinecap="round"
        />

        {/* Value arc (pathLength=100 -> dasharray is a direct percentage) */}
        <path
          d={ARC_PATH}
          pathLength={100}
          fill="none"
          stroke={valueColor}
          strokeWidth="6"
          strokeLinecap="round"
          strokeDasharray={`${pct} ${100 - pct}`}
          className="transition-[stroke-dasharray] duration-500 ease-out"
          style={glow}
        />

        {/* Quarter ticks */}
        {[0, 0.25, 0.5, 0.75, 1].map((f) => (
          <line
            key={f}
            {...tickAt(f, R - 10, R - 7)}
            stroke="currentColor"
            className="text-muted-foreground/50"
            strokeWidth="1.5"
          />
        ))}

        {/* Sustained ≥103 TFLOP/s target tick (emerald, full-width) */}
        <line
          {...tickAt(sustainedTarget / peak, R - 13, R - 4)}
          stroke="#10b981"
          strokeWidth="2"
        />

        <text
          x={CX}
          y={CY + 2}
          textAnchor="middle"
          className="fill-foreground font-mono"
          fontSize="19"
          fontWeight="600"
        >
          {tflops > 0 ? tflops.toFixed(1) : "—"}
        </text>
        <text
          x={CX}
          y={CY + 14}
          textAnchor="middle"
          className="fill-current text-muted-foreground font-mono"
          fontSize="7"
          letterSpacing="1"
        >
          TFLOP/S
        </text>
        <text
          x={CX}
          y={CY + 38}
          textAnchor="middle"
          className="fill-current text-muted-foreground/80 font-mono"
          fontSize="6.5"
        >
          {tflops > 0 ? `${(ratio * 100).toFixed(1)}% OF PEAK` : "STANDBY"}
        </text>
      </svg>

      <div className="mt-1 flex items-center gap-2 font-mono text-[9px] text-muted-foreground">
        <span className="flex items-center gap-1">
          <span className="h-1.5 w-1.5 rounded-full bg-telemetry-emerald" />
          TARGET {sustainedTarget}
        </span>
        <span>PEAK {peak.toFixed(1)}</span>
      </div>
    </div>
  );
}
