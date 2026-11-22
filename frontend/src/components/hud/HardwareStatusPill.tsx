import { useEffect, useRef, useState } from "react";
import { Activity, PowerOff, ShieldCheck } from "lucide-react";
import { counterLabel } from "@/lib/develop";
import {
  modelBadgeOf,
  vramRetentionSuspected,
  vramViewsLabel,
  type EngineMetrics,
  type EngineModelState,
  type VramOsSource,
} from "@/store/useEngineStore";
import { useEngineStore } from "@/store/useEngineStore";
import { computeTierThresholds } from "@/lib/tierThermometer";
import { cn } from "@/lib/utils";

/**
 * Hardware status at the foot of the sidebar (Director Mode, Design System §II.2): the card name, the dedicated
 * memory in use against the budget with a thin gauge, and the shared-memory spill, which must read 0.0 MB.
 * While a job runs the second line is its live step throughput instead. Any shared-memory spill turns the card
 * into a pulsing crimson alert. A click opens the diagnostic flyout above it for the deep telemetry.
 *
 * Since Z-122 the card carries **two** memory views, because Windows has two and they disagree after an unload
 * (Z-089 / Z-095): the bar stays on the effective figure the memory guard and the lease judge - the larger of
 * the runtime's own accounting and the process's OS commit - while the tooltip and the flyout spell both out,
 * and a flyout note explains the gap as WDDM segment retention rather than leaving a number that looks wrong.
 */

/** Dedicated memory the studio holds itself to when no card has been reported yet, in MB (the 24 GB fallback's 80% cap). */
const VRAM_BUDGET_FALLBACK_MB = 19661;

/** How a carried-forward OS reading reads: measured now, carried forward, or never measured. */
function osFreshnessWord(source: VramOsSource): string {
  if (source === "live") return "measured now";
  if (source === "last_sample") return "carried forward";
  return "not measured";
}

export function HardwareStatusPill({
  isGenerating,
  phase = "denoising",
  currentStep,
  totalSteps,
  stepTime,
  metrics,
  model,
  onUnload,
  isUnloading = false,
}: {
  isGenerating: boolean;
  /** Telemetry phase: names what the counter counts (layers while loading, tiles while decoding). */
  phase?: string;
  currentStep: number;
  totalSteps: number;
  stepTime: number;
  /** The engine store's figures: the effective dedicated memory, the spill, the throughput and both views. */
  metrics: EngineMetrics;
  /** What is resident (Z-125): the badge says `UNLOADED (IDLE)` after an idle unload rather than nothing. */
  model: EngineModelState;
  /** Manual Unload GPU action (Z-164). */
  onUnload?: () => void;
  isUnloading?: boolean;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const dedicatedVramMb = metrics.vram_allocated_mb;
  const sharedVramMb = metrics.vram_shared_mb;
  const tflops = metrics.tflops;
  const isPagingViolated = sharedVramMb > 0.0;
  const vramGb = (dedicatedVramMb / 1024).toFixed(1);
  // The budget is the card's own safe cap (Z-820): an 8 GB card reads near-cap when it is near-cap, not a
  // quarter of a 24 GB scale. Before the worker reports hardware, the historical fallback stands.
  const hardware = useEngineStore((s) => s.settings?.hardware ?? null);
  const vramBudgetMb = computeTierThresholds(hardware?.total_vram_mb ?? 0, hardware?.vram_cap_mb ?? null).safeCap || VRAM_BUDGET_FALLBACK_MB;
  const gaugePct = Math.min(100, (dedicatedVramMb / vramBudgetMb) * 100);
  const views = vramViewsLabel(metrics);
  const retention = vramRetentionSuspected(metrics);
  const badge = modelBadgeOf(model);

  // Close the flyout when clicking anywhere outside it.
  useEffect(() => {
    if (!isOpen) return;
    // pointerdown, not mousedown: a tap on a bare patch of page raises no mouse event on iOS
    const onDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setIsOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    return () => window.removeEventListener("pointerdown", onDown);
  }, [isOpen]);

  // Close it on Escape too (S-2, Z-844): a popover a keyboard cannot leave is a trap, and the
  // sweep had to click elsewhere to be rid of it.
  useEffect(() => {
    if (!isOpen) return;
    const onKey = (e: KeyboardEvent) => {
      if (e.key === "Escape") setIsOpen(false);
    };
    window.addEventListener("keydown", onKey);
    return () => window.removeEventListener("keydown", onKey);
  }, [isOpen]);

  const tone = isPagingViolated ? "alert" : isGenerating ? "busy" : "idle";

  return (
    <div ref={rootRef} className="relative">
      <button
        type="button"
        onClick={() => setIsOpen(!isOpen)}
        aria-expanded={isOpen}
        aria-haspopup="dialog"
        data-tone={tone}
        className={cn("hw-pill", isPagingViolated && "animate-pulse")}
        title={`Hardware diagnostics\n${views}`}
      >
        <span className="hw-dot" aria-hidden="true" />
        <span className="hw-text">
          <span className="hw-name-row">
            <span className="hw-name">{hardware?.device ?? "Card not reported yet"}</span>
            {badge !== null && (
              <span
                className={cn("hw-model", `is-${badge.tone}`)}
                data-model-state={model.state}
                title={badge.detail}
              >
                {badge.label}
              </span>
            )}
          </span>
          <span className="hw-line">
            {isGenerating ? (
              <>
                {counterLabel(phase, currentStep, totalSteps)}
                {phase === "denoising" ? ` - ${stepTime.toFixed(2)} s/it` : ""}
                {/* the engine reports no throughput for some pipelines: say nothing rather than 0 */}
                {phase === "denoising" && tflops > 0 ? ` - ${tflops.toFixed(0)} TFLOP/s` : ""}
              </>
            ) : (
              <>
                {vramGb}/{(vramBudgetMb / 1024).toFixed(1)} GB - {sharedVramMb.toFixed(1)} MB spill
              </>
            )}
          </span>
        </span>
        <Activity className="hw-icon" aria-hidden="true" />
        <span className="hw-gauge" aria-hidden="true">
          <span style={{ width: `${gaugePct}%` }} />
        </span>
      </button>

      {/* Flyout hardware diagnostics, opening upwards from the foot of the sidebar */}
      {isOpen && (
        <div role="dialog" aria-label="Hardware diagnostics" className="hw-flyout">
          <div className="flex items-center justify-between border-b border-[var(--border)] pb-2">
            <span className="font-semibold text-[var(--text)]">Hardware Diagnostics</span>
            <span className="text-[10px] text-[var(--text-3)]">Navi 31 - gfx1100</span>
          </div>

          {/* VRAM breakdown: the bar reads the effective figure; the two views behind it are named below */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-[var(--text-3)]">
              <span>Dedicated VRAM</span>
              <span className="text-[var(--text)]">{vramGb} GB / {(vramBudgetMb / 1024).toFixed(1)} GB</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-[var(--surface-2)]">
              <div
                className={cn(
                  "h-full rounded-full transition-all",
                  isPagingViolated
                    ? "bg-red-500"
                    : dedicatedVramMb > 22320
                      ? "bg-amber-400"
                      : "bg-emerald-400"
                )}
                style={{ width: `${gaugePct}%` }}
              />
            </div>
            <div className="flex justify-between text-[var(--text-3)]">
              <span>Runtime view</span>
              <span className="text-[var(--text)]">{Math.round(metrics.vram_runtime_mb)} MB</span>
            </div>
            <div className="flex justify-between text-[var(--text-3)]">
              <span>OS view</span>
              <span className="text-[var(--text)]">
                {metrics.vram_os_source === "unavailable"
                  ? "not measured"
                  : `${Math.round(metrics.vram_os_mb)} MB`}{" "}
                <span className="text-[var(--text-3)]">({osFreshnessWord(metrics.vram_os_source)})</span>
              </span>
            </div>
            <p className="text-[10px] leading-relaxed text-[var(--text-3)]">
              The bar reads the larger of the two, which is what the memory guard judges.
              {retention
                ? " The OS view sits above the runtime view because Windows keeps committed segments charged to the process after an unload: they are reusable by it, and only the process exiting returns them."
                : ""}
            </p>
          </div>

          {/* Shared memory guard */}
          <div className="flex items-center justify-between rounded-lg border border-[var(--border)] bg-[var(--surface)] p-2">
            <div className="flex items-center gap-2">
              <ShieldCheck
                className={cn("h-4 w-4", isPagingViolated ? "text-red-400" : "text-emerald-400")}
              />
              <span>WDDM Shared Memory</span>
            </div>
            <span className={isPagingViolated ? "font-bold text-red-400" : "font-bold text-emerald-400"}>
              {sharedVramMb.toFixed(1)} MB
            </span>
          </div>

          {/* Compute roofline */}
          <div className="flex justify-between pt-1 text-[var(--text-3)]">
            <span>Sustained BF16 Compute</span>
            <span className="text-[var(--text)]">
              {tflops.toFixed(1)} TFLOP/s ({tflops > 0 ? ((tflops / 124.2) * 100).toFixed(0) : 0}% Peak)
            </span>
          </div>

          {/* Manual Unload GPU action (Z-164) */}
          {onUnload && (
            <div className="flex items-center justify-between border-t border-[var(--border)] pt-2 mt-1">
              <span className="text-[11px] text-[var(--text-3)]">Resident pipeline</span>
              <button
                type="button"
                onClick={(e) => {
                  e.stopPropagation();
                  onUnload();
                }}
                disabled={isGenerating || isUnloading}
                className="hw-unload-btn"
                title="Release resident pipeline and free VRAM"
              >
                <PowerOff className="size-3" aria-hidden="true" />
                <span>{isUnloading ? "Unloading..." : "Unload GPU"}</span>
              </button>
            </div>
          )}
        </div>
      )}
    </div>
  );
}
