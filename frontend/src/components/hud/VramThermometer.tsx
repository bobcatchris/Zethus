import { cn, formatGb } from "@/lib/utils";
import { computeScaleTicks, computeTierThresholds, evaluateDynamicZone, type TierThresholds, type VramZoneName } from "@/lib/tierThermometer";
import { useEngineStore } from "@/store/useEngineStore";

/**
 * Dedicated VRAM thermometer, scaled to the card the worker actually found (Z-820).
 *
 * The zones come from the gateway's own figures (`total_vram_mb` / `vram_cap_mb`, lib/tierThermometer.ts):
 * a 24 GB card reads 20.8 / 21.8 / 24.0 exactly as it always did, and an 8, 12 or 16 GB card reads its own
 * cap, warning ceiling and physical size instead of a quarter of a 24 GB scale. Before the worker reports,
 * the historical 24 GB shape stands (the probe pins that fallback).
 */

export const MB_PER_GB = 1024;
/** The fallback shape, used only while no hardware has been reported (Z-820 fallback invariance). */
export const VRAM_TOTAL_MB = 24 * MB_PER_GB; // 24576 MB — full card
export const VRAM_SAFE_MB = 21280; // 20.8 GB operating cap (the fallback's own cap reads 80%)
export const VRAM_WARN_MB = 22320; // 21.8 GB tight-margin ceiling
export const VRAM_CLIFF_MB = 23347; // 22.8 GB WDDM paging cliff

export type VramZone = VramZoneName;

const ZONE_STYLES: Record<VramZone, { bar: string; label: string; text: string }> = {
  safe: {
    bar: "bg-telemetry-emerald shadow-neon-emerald",
    label: "SAFE OPERATING ZONE",
    text: "text-[var(--hud-safe-text)]",
  },
  warning: {
    bar: "bg-telemetry-amber shadow-[0_0_18px_-4px_rgba(245,158,11,0.5)]",
    label: "TIGHT MARGIN",
    text: "text-[var(--hud-warning-text)]",
  },
  alarm: {
    bar: "bg-telemetry-crimson shadow-neon-crimson animate-pulse",
    label: "DANGER — WDDM SPILL RISK",
    text: "text-[var(--hud-alarm-text)]",
  },
};

/** The zones for a dedicated reading against whatever hardware the store has reported. */
export function vramZone(dedicatedMb: number): VramZone {
  const hardware = useEngineStore.getState().settings?.hardware ?? null;
  return evaluateDynamicZone(dedicatedMb, computeTierThresholds(hardware?.total_vram_mb ?? 0, hardware?.vram_cap_mb ?? null));
}

interface VramThermometerProps {
  dedicatedMb: number;
  className?: string;
}

export function VramThermometer({ dedicatedMb, className }: VramThermometerProps) {
  const hardware = useEngineStore((s) => s.settings?.hardware ?? null);
  const thresholds: TierThresholds = computeTierThresholds(hardware?.total_vram_mb ?? 0, hardware?.vram_cap_mb ?? null);
  const ticks = computeScaleTicks(thresholds);
  const zone = evaluateDynamicZone(dedicatedMb, thresholds);
  const style = ZONE_STYLES[zone];
  const pct = Math.min(100, Math.max(0, (dedicatedMb / thresholds.total) * 100));
  const marker = (mb: number) => `${(mb / thresholds.total) * 100}%`;
  const gb = (mb: number) => (mb / MB_PER_GB).toFixed(1);

  return (
    <div className={cn("space-y-1.5", className)}>
      <div className="flex items-baseline justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          Dedicated VRAM
        </span>
        <span className="font-mono text-xs text-foreground">
          {formatGb(dedicatedMb)}
          <span className="text-muted-foreground"> / {formatGb(thresholds.total)} GB</span>
        </span>
      </div>

      {/* Thermometer track with threshold markers */}
      <div className="relative h-2.5 rounded-full bg-secondary overflow-visible">
        <div className="absolute inset-0 rounded-full border border-border/70" />
        <div
          className={cn(
            "absolute inset-y-0 left-0 rounded-full transition-all duration-500 ease-out",
            style.bar
          )}
          style={{ width: `${pct}%` }}
        />

        {/* Safe cap marker: the engine's own budget for this card */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-emerald/70"
          style={{ left: marker(thresholds.safeCap) }}
          title={`${gb(thresholds.safeCap)} GB safe operating cap`}
        />
        {/* Warning marker */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-amber/80"
          style={{ left: marker(thresholds.warningCeiling) }}
          title={`${gb(thresholds.warningCeiling)} GB tight-margin ceiling`}
        />
        {/* Cliff marker: just under the physical ceiling */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-crimson/80"
          style={{ left: marker(thresholds.cliff) }}
          title={`${gb(thresholds.cliff)} GB WDDM paging cliff`}
        />
      </div>

      {/* Scale */}
      <div className="relative h-3 font-mono text-[9px] text-muted-foreground/80">
        <span className="absolute left-0">{ticks.min}</span>
        <span className="absolute -translate-x-1/2 text-telemetry-emerald/90" style={{ left: marker(thresholds.safeCap) }}>
          {ticks.safe}
        </span>
        <span className="absolute -translate-x-1/2 text-telemetry-amber/90" style={{ left: marker(thresholds.warningCeiling) }}>
          {ticks.warn}
        </span>
        <span className="absolute right-0">{ticks.total}
          <span className="sr-only">GB</span>
        </span>
      </div>

      <div className={cn("text-[10px] font-semibold tracking-wide", style.text)}>
        {style.label}
      </div>
    </div>
  );
}
