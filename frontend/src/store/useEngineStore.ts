import { create } from "zustand";
import {
  DEFAULT_ENGINE_SETTINGS,
  type AttentionOption,
  type EngineSettings,
  type HardwareInfo,
  type MemoryProfileOption,
} from "@/lib/engineSettings";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Engine settings and the hardware the worker found (Z-050 / Z-052).
 *
 * The gateway serves both: GET /api/v1/settings holds the memory profile and the attention backend plus
 * the list the panel offers, GET /api/v1/system/health holds what the worker probed (card, driver backend,
 * installed VRAM, the cap the guard uses, which attention backends exist on this machine). A change is a
 * PUT; the worker applies it at the next job start and confirms it in the next health poll, which is why
 * `pending` is shown rather than the new value pretending to be live.
 */
interface EngineStoreState {
  settings: EngineSettings;
  hardware: HardwareInfo | null;
  status: "idle" | "loading" | "ready" | "error";
  error: string | null;
  /** True while a PUT is in flight. */
  saving: boolean;
  fetchSettings: () => Promise<void>;
  setMemoryProfile: (id: number) => Promise<boolean>;
  setAttention: (id: string) => Promise<boolean>;
  memoryProfiles: () => MemoryProfileOption[];
  attentionModes: () => AttentionOption[];
}

async function readSettings(): Promise<EngineSettings> {
  const [settingsRes, healthRes] = await Promise.all([
    fetch("/api/v1/settings"),
    fetch("/api/v1/system/health"),
  ]);
  const local = settingsRes.ok ? ((await settingsRes.json()) as Record<string, unknown>) : {};
  const health = healthRes.ok ? ((await healthRes.json()) as Record<string, unknown>) : {};
  const limits = (health.limits ?? {}) as Record<string, unknown>;
  const rawHw = (health.hardware ?? null) as HardwareInfo | null;
  const hardware: HardwareInfo | null =
    rawHw && rawHw.device
      ? rawHw
      : health.gpu
        ? {
            vendor: typeof health.rocm_hip === "string" ? "AMD" : String(health.gpu).includes("NVIDIA") ? "NVIDIA" : "AMD",
            backend: typeof health.rocm_hip === "string" ? "rocm" : "cuda",
            device: health.gpu as string,
            total_vram_mb: typeof limits.vram_dedicated_cap_mb === "number" ? Math.round((limits.vram_dedicated_cap_mb as number) / 0.85) : 24576,
            vram_cap_mb: typeof limits.vram_dedicated_cap_mb === "number" ? (limits.vram_dedicated_cap_mb as number) : 21280,
            attention_modes: ["auto", "veda", "flash", "sage", "sdpa"],
          }
        : null;
  return {
    ...DEFAULT_ENGINE_SETTINGS,
    ...(local as Partial<EngineSettings>),
    hardware,
    // the worker's word wins over the gateway's default, once it has reported
    memory_profile:
      typeof limits.memory_profile === "number"
        ? (limits.memory_profile as number)
        : ((local.memory_profile as number) ?? DEFAULT_ENGINE_SETTINGS.memory_profile),
    attention:
      typeof limits.attention === "string"
        ? (limits.attention as string)
        : ((local.attention as string) ?? DEFAULT_ENGINE_SETTINGS.attention),
  };
}

export const useEngineStore = create<EngineStoreState>()((set, get) => ({
  settings: DEFAULT_ENGINE_SETTINGS,
  hardware: null,
  status: "idle",
  error: null,
  saving: false,

  fetchSettings: async () => {
    set({ status: get().status === "ready" ? "ready" : "loading", error: null });
    try {
      const settings = await readSettings();
      set({ settings, hardware: settings.hardware, status: "ready", error: null });
    } catch (err) {
      set({ status: "error", error: err instanceof Error ? err.message : "gateway unreachable" });
    }
  },

  setMemoryProfile: async (id) => {
    set({ saving: true });
    try {
      const res = await fetch("/api/v1/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ memory_profile: id }),
      });
      if (!res.ok) throw new Error(`gateway refused the profile (${res.status})`);
      set({
        saving: false,
        settings: { ...get().settings, pending: { ...(get().settings.pending ?? {}), memory_profile: id } },
      });
      return true;
    } catch (err) {
      set({ saving: false, error: err instanceof Error ? err.message : "gateway unreachable" });
      return false;
    }
  },

  setAttention: async (id) => {
    set({ saving: true });
    try {
      const res = await fetch("/api/v1/settings", {
        method: "PUT",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({ attention: id }),
      });
      if (!res.ok) throw new Error(`gateway refused the attention backend (${res.status})`);
      set({
        saving: false,
        settings: { ...get().settings, pending: { ...(get().settings.pending ?? {}), attention: id } },
      });
      return true;
    } catch (err) {
      set({ saving: false, error: err instanceof Error ? err.message : "gateway unreachable" });
      return false;
    }
  },

  memoryProfiles: () => get().settings.memory_profiles,
  attentionModes: () => get().settings.attention_modes,
}));
