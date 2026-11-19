import { useState } from "react";
import { PowerOff } from "lucide-react";
import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { dispatchUnloadGpu } from "@/lib/gateway";
import { lastGenerationText } from "@/lib/lastGeneration";
import { unloadOutcome, type UnloadOutcome } from "@/lib/unloadOutcome";
import { isRunningStatus } from "@/lib/telemetryPhase";
import { useEngineStore } from "@/store/useEngineStore";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * The hardware status card at the foot of the sidebar (bottom-left of the UI).
 * Displays live GPU telemetry (dedicated VRAM, spill, throughput) and provides a 1-click
 * "Unload GPU" button to release any resident pipeline and free VRAM (Z-164).
 */
export function HardwareDock() {
  const telemetry = useZethusStore((s) => s.telemetry);
  const metrics = useEngineStore((s) => s.metrics);
  const model = useEngineStore((s) => s.model);
  const hardware = useEngineStore((s) => s.hardware);
  // One list for every surface (lib/telemetryPhase): a job on the native core runs in phases this dock does
  // not name, and while one runs the Unload button must not be offered - it would release the pipeline the
  // job is using.
  const isGenerating = isRunningStatus(telemetry?.status);
  const lastGenerationSeconds = useZethusStore((s) => s.lastGenerationSeconds);

  const [isUnloading, setIsUnloading] = useState(false);
  const [unload, setUnload] = useState<UnloadOutcome | null>(null);

  const handleUnload = async () => {
    if (isGenerating || isUnloading) return;
    setIsUnloading(true);
    setUnload(null);
    try {
      // The route answers 200 even when there was no worker to unload, so the sentence comes from the
      // outcome rules rather than from `ok` (Z-167).
      const res = await dispatchUnloadGpu();
      setUnload(unloadOutcome(res));
      if (res.ok) await useEngineStore.getState().refreshHealth();
    } finally {
      setIsUnloading(false);
    }
  };

  return (
    <div className="flex flex-col gap-1.5 w-full">
      <HardwareStatusPill
        isGenerating={isGenerating}
        phase={telemetry?.status}
        currentStep={telemetry?.step ?? 0}
        totalSteps={telemetry?.total_steps ?? 0}
        stepTime={telemetry?.step_time_s ?? 0}
        metrics={metrics}
        model={model}
        onUnload={handleUnload}
        isUnloading={isUnloading}
      />
      <div className="flex items-center justify-between px-0.5">
        <button
          type="button"
          onClick={handleUnload}
          disabled={isGenerating || isUnloading}
          className="hw-unload-btn"
          title="Unload resident pipeline and release VRAM (Z-164)"
          aria-label="Unload GPU"
        >
          <PowerOff className="size-3" aria-hidden="true" />
          <span>{isUnloading ? "Unloading..." : "Unload GPU"}</span>
        </button>
        {/* Z-650: the last completed generation's own duration, immediately to the right of Unload GPU */}
        <span
          className="hw-last-gen px-1 text-[10px] leading-tight text-[var(--text-3)] tabular-nums"
          data-last-generation={lastGenerationSeconds ?? ""}
          title="The last completed generation's time, from the job's own finished event (Z-650)"
        >
          {lastGenerationText(lastGenerationSeconds)}
        </span>
      </div>
      {/* What the click established, on its own line so the sentence wraps in the 240 px sidebar
          (`index.css --sidebar-w`) instead of being truncated to an ellipsis. */}
      {unload && (
        <p
          className={`px-0.5 text-[10px] leading-tight ${UNLOAD_TONE_CLASS[unload.tone]}`}
          title={unload.text}
          data-unload-tone={unload.tone}
        >
          {unload.text}
        </p>
      )}
    </div>
  );
}

/** Tone per outcome: a refusal is not an error the user caused, so it reads as a warning, not a red failure. */
const UNLOAD_TONE_CLASS: Record<UnloadOutcome["tone"], string> = {
  released: "text-[var(--text-3)]",
  dispatched: "text-amber-400",
  refused: "text-amber-400",
};
