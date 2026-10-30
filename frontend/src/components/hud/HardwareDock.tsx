import { useState } from "react";
import { PowerOff } from "lucide-react";
import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { dispatchUnloadGpu } from "@/lib/gateway";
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
  const isGenerating =
    telemetry?.status === "loading" ||
    telemetry?.status === "enhancing" ||
    telemetry?.status === "denoising" ||
    telemetry?.status === "decoding_vae";

  const [isUnloading, setIsUnloading] = useState(false);
  const [unloadError, setUnloadError] = useState<string | null>(null);

  const handleUnload = async () => {
    if (isGenerating || isUnloading) return;
    setIsUnloading(true);
    setUnloadError(null);
    try {
      const res = await dispatchUnloadGpu();
      if (!res.ok) {
        setUnloadError(res.error || "Unload failed");
      } else {
        await useEngineStore.getState().refreshHealth();
      }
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
        {unloadError && (
          <span className="text-[10px] text-red-400 truncate max-w-[120px]" title={unloadError}>
            {unloadError}
          </span>
        )}
      </div>
    </div>
  );
}
