import { useEffect, useRef, useState } from "react";
import { Activity, ShieldCheck } from "lucide-react";
import { counterLabel } from "@/lib/develop";
import { cn } from "@/lib/utils";

/**
 * Header Hardware Status Pill (Director Mode, Design System §II.2).
 * Replaces the 350px telemetry sidebar with a single unobtrusive pill:
 * idle shows silicon readiness, generation shows live step throughput, and
 * any WDDM shared-memory spill flips it to a pulsing crimson alert. Click
 * opens the flyout diagnostic inspector for deep telemetry.
 */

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

  // Close the inspector when clicking anywhere outside it.
  useEffect(() => {
    if (!isOpen) return;
    // pointerdown, not mousedown: a tap on a bare patch of page raises no mouse event on iOS
    const onDown = (e: PointerEvent) => {
      if (!rootRef.current?.contains(e.target as Node)) setIsOpen(false);
    };
    window.addEventListener("pointerdown", onDown);
    return () => window.removeEventListener("pointerdown", onDown);
  }, [isOpen]);

  return (
    <div ref={rootRef} className="relative">
      <button
        onClick={() => setIsOpen(!isOpen)}
        className={cn(
          "flex cursor-pointer items-center gap-2.5 whitespace-nowrap rounded-full border px-3 py-1.5 font-mono text-xs backdrop-blur-md transition-all",
          isPagingViolated
            ? "animate-pulse border-red-500/50 bg-red-950/60 text-red-300"
            : isGenerating
              ? "border-cyan-500/40 bg-studio-850/80 text-cyan-300 shadow-neon-cyan"
              : "border-white/10 bg-studio-900/60 text-emerald-400 hover:border-emerald-500/30"
        )}
        title="Hardware diagnostics"
      >
        <div
          className={cn(
            "h-2 w-2 rounded-full",
            isPagingViolated
              ? "animate-ping bg-red-500"
              : isGenerating
                ? "animate-pulse bg-cyan-400"
                : "bg-emerald-400"
          )}
        />

        {/* On a phone the pill keeps the one reading that matters (the counter, or the dedicated memory);
            the rest sits in the flyout a tap away, and a shared-memory spill still turns the whole pill red. */}
        {isGenerating ? (
          phase === "denoising" ? (
            <span>
              {counterLabel(phase, currentStep, totalSteps).toUpperCase()}
              <span className="max-sm:hidden">
                {" "}· {stepTime.toFixed(2)}s/it
                {/* the engine reports no throughput for some pipelines: say nothing rather than 0 */}
                {tflops > 0 ? ` · ${tflops.toFixed(0)} TFLOP/s` : ""}
              </span>
            </span>
          ) : (
            <span>{counterLabel(phase, currentStep, totalSteps).toUpperCase()}</span>
          )
        ) : (
          <span>
            <span className="max-sm:hidden">
              RX 7900 XTX | {sharedVramMb.toFixed(1)} MB Shared |{" "}
            </span>
            {vramGb} / 20.8 GB
          </span>
        )}

        <Activity className="h-3.5 w-3.5 opacity-60" />
      </button>

      {/* Flyout Hardware Diagnostic Inspector */}
      {isOpen && (
        <div className="absolute right-0 top-10 z-50 w-80 space-y-3 rounded-xl max-sm:fixed max-sm:inset-x-3 max-sm:top-12 max-sm:w-auto border border-white/10 bg-studio-900/95 p-4 font-mono text-xs shadow-2xl backdrop-blur-2xl">
          <div className="flex items-center justify-between border-b border-white/10 pb-2">
            <span className="font-semibold text-foreground">
              Hardware Diagnostics
            </span>
            <span className="text-[10px] text-muted-foreground">
              Navi 31 • gfx1100
            </span>
          </div>

          {/* VRAM breakdown */}
          <div className="space-y-1.5">
            <div className="flex justify-between text-muted-foreground">
              <span>Dedicated VRAM</span>
              <span className="text-foreground">{vramGb} GB / 20.8 GB</span>
            </div>
            <div className="h-2 w-full overflow-hidden rounded-full bg-studio-800">
              <div
                className={cn(
                  "h-full rounded-full transition-all",
                  isPagingViolated
                    ? "bg-red-500"
                    : dedicatedVramMb > 22320
                      ? "bg-amber-400"
                      : "bg-emerald-400"
                )}
                style={{
                  width: `${Math.min(100, (dedicatedVramMb / 21280) * 100)}%`,
                }}
              />
            </div>
          </div>

          {/* Shared memory guard */}
          <div className="flex items-center justify-between rounded-lg border border-white/5 bg-studio-850 p-2">
            <div className="flex items-center gap-2">
              <ShieldCheck
                className={cn(
                  "h-4 w-4",
                  isPagingViolated ? "text-red-400" : "text-emerald-400"
                )}
              />
              <span>WDDM Shared Memory</span>
            </div>
            <span
              className={
                isPagingViolated
                  ? "font-bold text-red-400"
                  : "font-bold text-emerald-400"
              }
            >
              {sharedVramMb.toFixed(1)} MB
            </span>
          </div>

          {/* Compute roofline */}
          <div className="flex justify-between pt-1 text-muted-foreground">
            <span>Sustained BF16 Compute</span>
            <span className="text-cyan-400">
              {tflops.toFixed(1)} TFLOP/s (
              {tflops > 0 ? ((tflops / 124.2) * 100).toFixed(0) : 0}% Peak)
            </span>
          </div>
        </div>
      )}
    </div>
  );
}
