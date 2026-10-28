import { create } from "zustand";
import {
  DEFAULT_ENGINE_SETTINGS,
  type AttentionOption,
  type EngineSettings,
  type HardwareInfo,
  type MemoryProfileOption,
} from "@/lib/engineSettings";
import {
  engineIdentity,
  resolveEngineKind,
  UNKNOWN_ENGINE,
  type EngineIdentity,
} from "@/lib/engineKind";
import { useZethusStore } from "@/store/useZethusStore";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Engine settings, the hardware the worker found, which engine is running, and the three live numbers the
 * HUD gauges draw (Z-050 / Z-052 / Z-055).
 *
 * The gateway serves the settings and the health: GET /api/v1/settings holds the memory profile and the
 * attention backend plus the list the panel offers, GET /api/v1/system/health holds what the worker probed
 * (card, driver backend, installed VRAM, the cap the guard uses, which attention backends exist on this
 * machine) and now also which engine answered (`lib/engineKind.ts`). A change is a PUT; the worker applies
 * it at the next job start and confirms it in the next health poll, which is why `pending` is shown rather
 * than the new value pretending to be live.
 *
 * The telemetry socket belongs to `useZethusStore` (it owns the connection, the latent frames and the job
 * lifecycle). This store subscribes to it and keeps the three figures the gauges read — memory in use,
 * shared-memory spill, sustained TFLOP/s — under the names the wire uses, so a HUD component asks this store
 * and never has to know whether a packet called it `vram_dedicated_mb` or `vram_allocated_mb`.
 */
interface EngineStoreState {
  settings: EngineSettings;
  hardware: HardwareInfo | null;
  status: "idle" | "loading" | "ready" | "error";
  error: string | null;
  /** True while a PUT is in flight. */
  saving: boolean;
  /** The three live gauges, fed from the telemetry socket (or the health's last sample before one arrives). */
  metrics: EngineMetrics;
  /** Which process runs the models: the Python worker today, `zethus-core` once the native backend lands. */
  engine: EngineIdentity;
  fetchSettings: () => Promise<void>;
  /** Re-read the health alone (the pill's poll): hardware, engine and, if the socket is silent, the memory. */
  refreshHealth: () => Promise<void>;
  setMemoryProfile: (id: number) => Promise<boolean>;
  setAttention: (id: string) => Promise<boolean>;
  memoryProfiles: () => MemoryProfileOption[];
  attentionModes: () => AttentionOption[];
  /** Route one raw telemetry packet's figures into `metrics`. Unknown fields never zero a known reading. */
  ingestTelemetry: (raw: Record<string, unknown>) => void;
  /** Follow `useZethusStore`'s telemetry for the life of the app. Safe to call twice; returns the detach. */
  attachTelemetry: () => () => void;
  /** Poll the health so the pill and the card stay honest. Safe to call twice; returns the stop. */
  startHealthPoll: (intervalMs?: number) => () => void;
}

/**
 * The HUD's three figures, under the wire's own names. `vram_allocated_mb` is what the native backend plan
 * calls the dedicated memory the engine holds (`vram_dedicated_mb` on the Python worker's packets); the two
 * are the same reading and both are accepted. `updated_at` is epoch ms, 0 until something reported.
 */
export interface EngineMetrics {
  vram_allocated_mb: number;
  vram_shared_mb: number;
  tflops: number;
  updated_at: number;
  /** "socket" once a live packet carried a figure; "health" when only the health's last sample has; "none". */
  source: "socket" | "health" | "none";
}

export const EMPTY_ENGINE_METRICS: EngineMetrics = {
  vram_allocated_mb: 0,
  vram_shared_mb: 0,
  tflops: 0,
  updated_at: 0,
  source: "none",
};

const finite = (value: unknown): number | null =>
  typeof value === "number" && Number.isFinite(value) ? value : null;

/** The first of `keys` the packet carries as a finite number. */
function pick(raw: Record<string, unknown>, keys: readonly string[]): number | null {
  for (const key of keys) {
    const value = finite(raw[key]);
    if (value !== null) return value;
  }
  return null;
}

/**
 * One packet's figures against what the HUD already shows. A packet that carries no throughput (the worker's
 * 1 Hz `vram` sample, a lifecycle event) leaves the last reading standing instead of dropping the gauge to
 * zero; a packet that carries nothing at all leaves the whole record untouched.
 */
export function readEngineMetrics(raw: Record<string, unknown>, previous: EngineMetrics): EngineMetrics {
  const allocated = pick(raw, ["vram_allocated_mb", "vram_dedicated_mb", "vram_dedicated_used_mb"]);
  const shared = pick(raw, ["vram_shared_mb"]);
  const tflops = pick(raw, ["tflops", "tflops_sustained"]);
  if (allocated === null && shared === null && tflops === null) return previous;
  return {
    vram_allocated_mb: allocated ?? previous.vram_allocated_mb,
    vram_shared_mb: shared ?? previous.vram_shared_mb,
    tflops: tflops ?? previous.tflops,
    updated_at: Date.now(),
    source: "socket",
  };
}

/**
 * The health's own last VRAM sample (the worker's most recent `vram` event, relayed by the gateway). Only
 * used before the socket has said anything: a 10 s poll must never overwrite a fresher live reading.
 */
export function readHealthMetrics(
  health: Record<string, unknown>,
  previous: EngineMetrics,
): EngineMetrics {
  if (previous.source === "socket") return previous;
  const allocated = pick(health, ["vram_dedicated_used_mb", "vram_allocated_mb", "vram_dedicated_mb"]);
  const shared = pick(health, ["vram_shared_mb"]);
  if (allocated === null && shared === null) return previous;
  return {
    vram_allocated_mb: allocated ?? previous.vram_allocated_mb,
    vram_shared_mb: shared ?? previous.vram_shared_mb,
    tflops: previous.tflops,
    updated_at: Date.now(),
    source: "health",
  };
}

/** The `hardware` block, with the flat fields of an older gateway filled in (msg-011 item 2). */
function readHardware(health: Record<string, unknown>): HardwareInfo | null {
  const limits = (health.limits ?? {}) as Record<string, unknown>;
  const raw = (health.hardware ?? null) as HardwareInfo | null;
  if (raw && raw.device) return raw;
  if (!health.gpu) return null;
  const isNvidia = String(health.gpu).includes("NVIDIA");
  return {
    vendor: isNvidia ? "NVIDIA" : "AMD",
    backend: typeof health.rocm_hip === "string" ? "rocm" : isNvidia ? "cuda" : "rocm",
    device: String(health.gpu),
    total_vram_mb:
      typeof limits.vram_dedicated_cap_mb === "number"
        ? Math.round((limits.vram_dedicated_cap_mb as number) / 0.85)
        : 24576,
    vram_cap_mb:
      typeof limits.vram_dedicated_cap_mb === "number"
        ? (limits.vram_dedicated_cap_mb as number)
        : 21280,
    attention_modes: ["auto", "veda", "flash", "sage", "sdpa"],
  };
}

async function readHealth(): Promise<Record<string, unknown>> {
  try {
    const res = await fetch("/api/v1/system/health");
    if (!res.ok) return {};
    return (await res.json()) as Record<string, unknown>;
  } catch {
    return {};
  }
}

async function readSettings(): Promise<EngineSettings> {
  const [settingsRes, health] = await Promise.all([fetch("/api/v1/settings"), readHealth()]);
  const local = settingsRes.ok ? ((await settingsRes.json()) as Record<string, unknown>) : {};
  const limits = (health.limits ?? {}) as Record<string, unknown>;
  return {
    ...DEFAULT_ENGINE_SETTINGS,
    ...(local as Partial<EngineSettings>),
    hardware: readHardware(health),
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

/** One telemetry subscription for the whole app, however many components call `attachTelemetry`. */
let detachTelemetry: (() => void) | null = null;
let stopHealthPoll: (() => void) | null = null;

export const useEngineStore = create<EngineStoreState>()((set, get) => ({
  settings: DEFAULT_ENGINE_SETTINGS,
  hardware: null,
  status: "idle",
  error: null,
  saving: false,
  metrics: EMPTY_ENGINE_METRICS,
  engine: UNKNOWN_ENGINE,

  fetchSettings: async () => {
    set({ status: get().status === "ready" ? "ready" : "loading", error: null });
    try {
      const [settings, health] = await Promise.all([readSettings(), readHealth()]);
      set({
        settings,
        hardware: settings.hardware,
        status: "ready",
        error: null,
        engine: engineIdentity(resolveEngineKind(health)),
        metrics: readHealthMetrics(health, get().metrics),
      });
    } catch (err) {
      set({ status: "error", error: err instanceof Error ? err.message : "gateway unreachable" });
    }
  },

  refreshHealth: async () => {
    const health = await readHealth();
    if (Object.keys(health).length === 0) {
      // the gateway did not answer: say so rather than keep a stale engine claim
      set({ engine: engineIdentity(resolveEngineKind(null)) });
      return;
    }
    set((state) => ({
      hardware: readHardware(health) ?? state.hardware,
      engine: engineIdentity(resolveEngineKind(health)),
      metrics: readHealthMetrics(health, state.metrics),
    }));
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

  ingestTelemetry: (raw) => {
    set((state) => ({ metrics: readEngineMetrics(raw, state.metrics) }));
  },

  attachTelemetry: () => {
    if (detachTelemetry !== null) return detachTelemetry;
    // The socket store keeps one telemetry object; every change to it carries whatever figures arrived.
    const unsubscribe = useZethusStore.subscribe((state, previous) => {
      if (state.telemetry === null || state.telemetry === previous.telemetry) return;
      get().ingestTelemetry(state.telemetry as unknown as Record<string, unknown>);
    });
    detachTelemetry = () => {
      unsubscribe();
      detachTelemetry = null;
    };
    return detachTelemetry;
  },

  startHealthPoll: (intervalMs = 10000) => {
    if (stopHealthPoll !== null) return stopHealthPoll;
    void get().refreshHealth();
    const timer = setInterval(() => void get().refreshHealth(), intervalMs);
    stopHealthPoll = () => {
      clearInterval(timer);
      stopHealthPoll = null;
    };
    return stopHealthPoll;
  },
}));
