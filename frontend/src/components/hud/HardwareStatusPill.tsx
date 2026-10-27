import { useEffect, useRef, useState } from "react";
import { Activity, ShieldCheck } from "lucide-react";
import { counterLabel } from "@/lib/develop";
import { cn } from "@/lib/utils";

/**
 * Hardware status at the foot of the sidebar (Director Mode, Design System §II.2): the card name, the dedicated
 * memory in use against the budget with a thin gauge, and the shared-memory spill, which must read 0.0 MB.
 * While a job runs the second line is its live step throughput instead. Any shared-memory spill turns the card
 * into a pulsing crimson alert. A click opens the diagnostic flyout above it for the deep telemetry.
 */

/** Dedicated memory the studio holds itself to, in MB (20.8 GB). */
const VRAM_BUDGET_MB = 21280;

export function HardwareStatusPill({
  isGenerating,
  phase = "denoising",
  currentStep,
  totalSteps,
  stepTime,
  dedicatedVramMb,
  sharedVramMb,
  tflops,
}: {
  isGenerating: boolean;
  /** Telemetry phase: names what the counter counts (layers while loading, tiles while decoding). */
  phase?: string;
  currentStep: number;
  totalSteps: number;
  stepTime: number;
  dedicatedVramMb: number;
  sharedVramMb: number;
  tflops: number;
}) {
  const [isOpen, setIsOpen] = useState(false);
  const rootRef = useRef<HTMLDivElement>(null);
  const isPagingViolated = sharedVramMb > 0.0;
  const vramGb = (dedicatedVramMb / 1024).toFixed(1);
  const gaugePct = Math.min(100, (dedicatedVramMb / VRAM_BUDGET_MB) * 100);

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
        title="Hardware diagnostics"
      >
        <span className="hw-dot" aria-hidden="true" />
        <span className="hw-text">
          <span className="hw-name">RX 7900 XTX</span>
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
                {vramGb}/20.8 GB - {sharedVramMb.toFixed(1)} MB spill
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

          {/* VRAM breakdown */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-[var(--text-3)]">
              <span>Dedicated VRAM</span>
              <span className="text-[var(--text)]">{vramGb} GB / 20.8 GB</span>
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
        </div>
      )}
    </div>
  );
}
