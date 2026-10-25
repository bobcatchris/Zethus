import { cn, formatGb } from "@/lib/utils";

/**
 * Dedicated VRAM thermometer for the RX 7900 XTX (24 GB GDDR6).
 *
 * Zone contract (PRD §4.4 / §5.1):
 * - 🟢 Emerald: 0 – 20.8 GB (21,280 MB) — Safe Operating Zone
 * - 🟡 Amber:   20.8 – 21.8 GB (22,320 MB) — Tight Margin
 * - 🔴 Crimson: > 21.8 GB — Danger Zone approaching the 22.8 GB WDDM cliff
 */

export const MB_PER_GB = 1024;
export const VRAM_TOTAL_MB = 24 * MB_PER_GB; // 24576 MB — full card
export const VRAM_SAFE_MB = 21280; // 20.8 GB operating cap
export const VRAM_WARN_MB = 22320; // 21.8 GB tight-margin ceiling
export const VRAM_CLIFF_MB = 23347; // 22.8 GB WDDM paging cliff

export type VramZone = "safe" | "warning" | "alarm";

export function vramZone(dedicatedMb: number): VramZone {
  if (dedicatedMb > VRAM_WARN_MB) return "alarm";
  if (dedicatedMb > VRAM_SAFE_MB) return "warning";
  return "safe";
}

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

interface VramThermometerProps {
  dedicatedMb: number;
  className?: string;
}

export function VramThermometer({ dedicatedMb, className }: VramThermometerProps) {
  const zone = vramZone(dedicatedMb);
  const style = ZONE_STYLES[zone];
  const pct = Math.min(100, Math.max(0, (dedicatedMb / VRAM_TOTAL_MB) * 100));
  const marker = (mb: number) => `${(mb / VRAM_TOTAL_MB) * 100}%`;

  return (
    <div className={cn("space-y-1.5", className)}>
      <div className="flex items-baseline justify-between">
        <span className="text-[10px] font-semibold uppercase tracking-widest text-muted-foreground">
          Dedicated VRAM
        </span>
        <span className="font-mono text-xs text-foreground">
          {formatGb(dedicatedMb)}
          <span className="text-muted-foreground"> / {formatGb(VRAM_TOTAL_MB)} GB</span>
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

        {/* 20.8 GB safe cap marker */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-emerald/70"
          style={{ left: marker(VRAM_SAFE_MB) }}
          title="20.8 GB safe operating cap"
        />
        {/* 21.8 GB warning marker */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-amber/80"
          style={{ left: marker(VRAM_WARN_MB) }}
          title="21.8 GB tight-margin ceiling"
        />
        {/* 22.8 GB WDDM cliff marker */}
        <div
          className="absolute -top-1 bottom-[-4px] w-px bg-telemetry-crimson/80"
          style={{ left: marker(VRAM_CLIFF_MB) }}
          title="22.8 GB WDDM paging cliff"
        />
      </div>

      {/* Scale */}
      <div className="relative h-3 font-mono text-[9px] text-muted-foreground/80">
        <span className="absolute left-0">0</span>
        <span className="absolute -translate-x-1/2 text-telemetry-emerald/90" style={{ left: marker(VRAM_SAFE_MB) }}>
          20.8
        </span>
        <span className="absolute -translate-x-1/2 text-telemetry-amber/90" style={{ left: marker(VRAM_WARN_MB) }}>
          21.8
        </span>
        <span className="absolute right-0">24.0
          <span className="sr-only">GB</span>
        </span>
      </div>

      <div className={cn("text-[10px] font-semibold tracking-wide", style.text)}>
        {style.label}
      </div>
    </div>
  );
}
