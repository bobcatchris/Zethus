// Dynamic VRAM tier thresholds for the HUD (Z-820, GPU auto-tiering).
//
// The gateway reports the card it actually found (`hardware.total_vram_mb`) and the safe operating cap the
// engine enforces on it (`hardware.vram_cap_mb`), per tier: a 24 GB card runs to 85% of physical, 16 GB to
// 80%, 12 GB to 80%, 8 GB to 75% — the cap figure arrives, it is never derived here when present. The zones
// are proportioned to that pair, so an 8 GB card's thermometer reads near-cap when it is near-cap instead of
// reading a quarter of a 24 GB scale (the defect the Z-820 audit pinned on the hardcoded 24 GB constants).
//
// The formulas mirror tools/ops/probe_wb_z820_tier_thermometer.mjs, which pins them across the four tiers
// plus the fallback. Fallback: when nothing has been reported yet, the panel keeps the historical 24 GB
// shape (24,576 MB total, 80% safe cap) rather than inventing zeros.

export interface TierThresholds {
  /** Total installed VRAM in MB, as the driver/core reported it. */
  total: number;
  /** The safe operating cap in MB (the engine's own budget). */
  safeCap: number;
  /** Where the amber zone starts: partway up the headroom between cap and physical. */
  warningCeiling: number;
  /** Where the crimson zone starts, just under the physical ceiling. */
  cliff: number;
}

export type VramZoneName = "safe" | "warning" | "alarm";

/** The shape the panel falls back to when the worker has not reported hardware yet (Z-820 fallback invariance). */
export const VRAM_FALLBACK_TOTAL_MB = 24576;
export const VRAM_FALLBACK_CAP_RATIO = 0.8;

/** Dynamic safe/warn/cliff thresholds from the card's own figures; zeros fall back to the 24 GB shape. */
export function computeTierThresholds(totalMb: number, capMb: number | null = null): TierThresholds {
  const total = totalMb && totalMb > 0 ? totalMb : VRAM_FALLBACK_TOTAL_MB;
  const safeCap = capMb && capMb > 0 ? capMb : Math.round(total * VRAM_FALLBACK_CAP_RATIO);
  const warningCeiling = Math.round(safeCap + (total - safeCap) * 0.5);
  const cliff = Math.max(safeCap, total - (total >= 16384 ? 1024 : 512));
  return { total, safeCap, warningCeiling, cliff };
}

/** Which zone a dedicated reading sits in, against this card's own thresholds. */
export function evaluateDynamicZone(dedicatedMb: number, thresholds: TierThresholds): VramZoneName {
  if (dedicatedMb > thresholds.warningCeiling) return "alarm";
  if (dedicatedMb > thresholds.safeCap) return "warning";
  return "safe";
}

/** The three GB figures under the thermometer, scaled to this card. */
export function computeScaleTicks(thresholds: TierThresholds): { min: string; safe: string; warn: string; total: string } {
  return {
    min: "0",
    safe: (thresholds.safeCap / 1024).toFixed(1),
    warn: (thresholds.warningCeiling / 1024).toFixed(1),
    total: (thresholds.total / 1024).toFixed(1),
  };
}

/** The tier thresholds for whatever hardware the engine store has reported (or the 24 GB fallback). */
export function thresholdsFor(hardware: { total_vram_mb: number | null; vram_cap_mb: number | null } | null | undefined): TierThresholds {
  return computeTierThresholds(hardware?.total_vram_mb ?? 0, hardware?.vram_cap_mb ?? null);
}
