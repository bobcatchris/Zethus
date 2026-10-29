import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { useEngineStore } from "@/store/useEngineStore";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * The hardware status card at the foot of the sidebar. The run's phase and step come from the live telemetry
 * socket; the figures the card prints (the effective dedicated memory, the shared-memory spill, sustained
 * TFLOP/s, and since Z-122 the runtime and OS views behind the bar) come from the engine store, which accepts
 * both wire names for them (Z-055) and keeps the two memory views apart instead of collapsing them.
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
  return (
    <HardwareStatusPill
      isGenerating={isGenerating}
      phase={telemetry?.status}
      currentStep={telemetry?.step ?? 0}
      totalSteps={telemetry?.total_steps ?? 0}
      stepTime={telemetry?.step_time_s ?? 0}
      metrics={metrics}
      model={model}
    />
  );
}
