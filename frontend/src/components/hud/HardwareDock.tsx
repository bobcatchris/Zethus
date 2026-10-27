import { HardwareStatusPill } from "@/components/hud/HardwareStatusPill";
import { useZethusStore } from "@/store/useZethusStore";

/** The hardware status card at the foot of the sidebar, fed by the live telemetry socket. */
export function HardwareDock() {
  const telemetry = useZethusStore((s) => s.telemetry);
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
      dedicatedVramMb={telemetry?.vram_dedicated_mb ?? 0}
      sharedVramMb={telemetry?.vram_shared_mb ?? 0}
      tflops={telemetry?.tflops_sustained ?? 0}
    />
  );
}
