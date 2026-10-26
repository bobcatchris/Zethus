import { useZethusStore } from "@/store/useZethusStore";
import type { TelemetryPacket } from "@/types/zethus";

/**
 * Dev-only telemetry simulator. Drives `useZethusStore` exactly like the
 * `/ws/live` socket would (loading -> denoising -> VAE decode -> complete ->
 * idle, looping) so Sessions 2/3 can integrate before Zethus Core lands.
 *
 * Enable with VITE_ZETHUS_MOCK=1 (npm run dev). Values follow the PRD §5.1
 * hardware ground truth: ≥103 sustained TFLOP/s, dedicated VRAM well under
 * the 20.8 GB cap, and shared GPU memory strictly 0.0 MB.
 */

const TOTAL_STEPS = 20;
const TICK_MS = 500;

type Phase = "loading" | "denoising" | "decoding_vae" | "complete" | "idle";

interface MockState {
  phase: Phase;
  tick: number;
  step: number;
  vram: number;
  temp: number;
}

const jitter = (amp: number) => (Math.random() - 0.5) * 2 * amp;
const clamp = (v: number, lo: number, hi: number) => Math.min(hi, Math.max(lo, v));

export function startMockTelemetry(intervalMs = TICK_MS): () => void {
  const store = useZethusStore.getState();
  store.setConnection("open");

  const state: MockState = {
    phase: "loading",
    tick: 0,
    step: 0,
    vram: 3260,
    temp: 44,
  };

  const timer = setInterval(() => {
    const s = useZethusStore.getState();

    switch (state.phase) {
      case "loading": {
        state.tick += 1;
        state.vram = clamp(state.vram + 2600, 0, 16420);
        state.temp = clamp(state.temp + 3.5, 40, 71);
        if (state.tick >= 5) {
          state.phase = "denoising";
          state.tick = 0;
          state.step = 0;
        }
        break;
      }
      case "denoising": {
        state.step += 1;
        state.temp = clamp(state.temp + 0.6, 40, 71);
        state.vram = 16420 + jitter(38);
        if (state.step >= TOTAL_STEPS) {
          state.phase = "decoding_vae";
        }
        break;
      }
      case "decoding_vae": {
        state.tick += 1;
        state.temp = clamp(state.temp - 1.2, 40, 71);
        if (state.tick >= 6) {
          state.phase = "complete";
          state.tick = 0;
        }
        break;
      }
      case "complete": {
        state.tick += 1;
        if (state.tick >= 3) {
          state.phase = "idle";
          state.tick = 0;
        }
        break;
      }
      case "idle": {
        state.tick += 1;
        state.vram = clamp(state.vram - 3000, 3260, 16420);
        state.temp = clamp(state.temp - 4, 44, 80);
        if (state.tick >= 4) {
          state.phase = "loading";
          state.tick = 0;
          state.step = 0;
          state.vram = 3260;
          state.temp = 44;
        }
        break;
      }
    }

    const denoising = state.phase === "denoising";
    const wave = Math.sin(state.step / 2.7);
    const tflops = denoising
      ? clamp(104.6 + wave * 1.6 + jitter(0.4), 0, 124.2)
      : state.phase === "decoding_vae"
        ? 38 + jitter(3)
        : 0;
    const stepTime = denoising ? 3.08 + jitter(0.14) : 0;
    const remaining = denoising ? TOTAL_STEPS - state.step : state.phase === "decoding_vae" ? 3 : 0;

    const packet: TelemetryPacket = {
      job_id: "zethus_mock_job",
      status: state.phase,
      step: state.step,
      total_steps: TOTAL_STEPS,
      step_time_s: stepTime,
      denoise_elapsed_s: denoising ? state.step * 3.1 : 0,
      eta_s: remaining > 0 ? remaining * 3.1 : 0,
      tflops_sustained: tflops,
      teacache_skipped: denoising && state.step % 4 === 0,
      vram_dedicated_mb: Math.round(state.vram),
      vram_shared_mb: 0, // WDDM zero-spill invariant
      cu_occupancy_pct: denoising
        ? Math.round(clamp(96 + jitter(2.5), 0, 100))
        : state.phase === "decoding_vae"
          ? Math.round(clamp(58 + jitter(5), 0, 100))
          : 0,
      gpu_temp_c: Math.round(state.temp * 10) / 10,
    };

    s.ingestPacket(packet);

    if (state.phase === "complete" && state.tick === 1) {
      useZethusStore.setState({ stepTimes: [], teacacheSkips: 0 });
      // Same lifecycle event the real socket emits; a mock MP4 can be pointed
      // at VITE_ZETHUS_MOCK_VIDEO_URL to exercise completed-video playback.
      const mockVideoUrl = import.meta.env.VITE_ZETHUS_MOCK_VIDEO_URL;
      s.recordJobOutcome({
        event: "job_completed",
        job_id: "zethus_mock_job",
        ...(typeof mockVideoUrl === "string" && mockVideoUrl.length > 0
          ? { video_url: mockVideoUrl }
          : {}),
      });
    }
  }, intervalMs);

  return () => {
    clearInterval(timer);
    useZethusStore.getState().setConnection("closed");
  };
}
