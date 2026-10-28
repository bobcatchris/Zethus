import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { useEngineStore } from "@/store/useEngineStore";
import { useZethusStore } from "@/store/useZethusStore";

/**
 * The hardware status card at the foot of the sidebar. The run's phase and step come from the live telemetry
 * socket; the three figures the card prints (memory in use, shared-memory spill, sustained TFLOP/s) come from
 * the engine store, which accepts both wire names for them (Z-055).
 */
export function HardwareDock() {
  const telemetry = useZethusStore((s) => s.telemetry);
  const metrics = useEngineStore((s) => s.metrics);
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
      dedicatedVramMb={metrics.vram_allocated_mb}
      sharedVramMb={metrics.vram_shared_mb}
      tflops={metrics.tflops}
    />
  );
}
