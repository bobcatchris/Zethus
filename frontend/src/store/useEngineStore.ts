import { create } from "zustand";
import { boundedFetch, HEALTH_TIMEOUT_MS, SMALL_READ_TIMEOUT_MS, timeoutSentence } from "@/lib/boundedFetch";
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
import { parseCard, type CardLive } from "@/lib/cardFree";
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
  /** What is resident in the engine right now (Z-125): loaded, idle-unloaded, or the worker gone. */
  model: EngineModelState;
  /**
   * What the card has free, as the gateway read it at the last poll while this tab was in view (owner msg-61: the top bar says
   * "5070 Ti - 14.1 GB free"). Null until the first answer, and where the gateway cannot read the card.
   */
  card: CardLive | null;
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
 * The HUD's figures, under the wire's own names. `vram_allocated_mb` is what the native backend plan calls the
 * dedicated memory the engine holds (`vram_dedicated_mb` on the Python worker's packets); the two are the same
 * reading and both are accepted. `updated_at` is epoch ms, 0 until something reported.
 *
 * Since Z-089 there are **two** dedicated views and the HUD shows both (Z-122). `vram_runtime_mb` is the
 * runtime's own accounting - what the engine believes it holds. `vram_os_mb` is the process's OS (WDDM) commit,
 * which keeps charged segments after an unload: they are reusable by the process, but only process exit returns
 * them to the OS, so a worker that unloaded a pipeline still reads gigabytes in this view. The bar stays on
 * `vram_allocated_mb`, the effective figure the memory guard and the hardware lease judge (`max` of the two);
 * the pair is what the tooltip and the flyout explain.
 */
export interface EngineMetrics {
  /** The effective dedicated figure the guard and the lease judge: `max(runtime, os)`. */
  vram_allocated_mb: number;
  vram_shared_mb: number;
  tflops: number;
  updated_at: number;
  /** "socket" once a live packet carried a figure; "health" when only the health's last sample has; "none". */
  source: "socket" | "health" | "none";
  /** The runtime's own dedicated view (`vram_dedicated_runtime_mb`, or `vram_dedicated_mb`). */
  vram_runtime_mb: number;
  /** The OS (WDDM) commit of the process (`vram_dedicated_os_mb`); 0 when the gateway published none. */
  vram_os_mb: number;
  /** How fresh the OS figure is; a missing provenance key reads `unavailable`, never `live` (Z-104). */
  vram_os_source: VramOsSource;
  /** Age of a carried-forward OS figure, in seconds; null when the gateway did not say. */
  vram_os_age_s: number | null;
}

/** How fresh the OS (WDDM) reading is: measured now, carried forward, or never measured. */
export type VramOsSource = "live" | "last_sample" | "unavailable";

export const EMPTY_ENGINE_METRICS: EngineMetrics = {
  vram_allocated_mb: 0,
  vram_shared_mb: 0,
  tflops: 0,
  updated_at: 0,
  source: "none",
  vram_runtime_mb: 0,
  vram_os_mb: 0,
  vram_os_source: "unavailable",
  vram_os_age_s: null,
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
 * The freshness of an OS reading, from whichever name the wire used: `vram_dedicated_os_source` when the gateway
 * publishes it (Z-104), else the worker's own `vram_dedicated_os_sampled` flag on a live `vram` event. A missing
 * key is not a measurement, so the caller falls back to `unavailable` rather than to `live`.
 */
function osSourceOf(raw: Record<string, unknown>): VramOsSource | null {
  const word = raw.vram_dedicated_os_source;
  if (word === "live" || word === "last_sample" || word === "unavailable") return word;
  const sampled = raw.vram_dedicated_os_sampled;
  if (typeof sampled === "boolean") return sampled ? "live" : "unavailable";
  return null;
}

type VramView = Pick<
  EngineMetrics,
  "vram_allocated_mb" | "vram_runtime_mb" | "vram_os_mb" | "vram_os_source" | "vram_os_age_s"
>;

/**
 * The dual memory view of one packet, or null when it carries no memory reading at all. The effective figure is
 * the gateway's own when it publishes one, else the larger of the two views - never the runtime figure alone,
 * which under-reports by whatever the OS still holds.
 */
function vramView(raw: Record<string, unknown>, previous: EngineMetrics): VramView | null {
  const runtime = pick(raw, ["vram_dedicated_runtime_mb", "vram_dedicated_mb"]);
  const os = pick(raw, ["vram_dedicated_os_mb"]);
  const effective = pick(raw, ["vram_dedicated_used_mb", "vram_dedicated_effective_mb", "vram_allocated_mb"]);
  if (runtime === null && os === null && effective === null) return null;
  const nextRuntime = runtime ?? previous.vram_runtime_mb;
  const nextOs = os ?? previous.vram_os_mb;
  const source = osSourceOf(raw) ?? (os !== null ? "live" : previous.vram_os_source);
  const age = pick(raw, ["vram_dedicated_os_age_s"]);
  return {
    vram_allocated_mb: effective ?? Math.max(nextRuntime, nextOs),
    vram_runtime_mb: nextRuntime,
    vram_os_mb: nextOs,
    vram_os_source: source,
    vram_os_age_s: age ?? (source === "last_sample" ? previous.vram_os_age_s : null),
  };
}

/**
 * One packet's figures against what the HUD already shows. A packet that carries no throughput (the worker's
 * 1 Hz `vram` sample, a lifecycle event) leaves the last reading standing instead of dropping the gauge to
 * zero; a packet that carries nothing at all leaves the whole record untouched.
 */
export function readEngineMetrics(raw: Record<string, unknown>, previous: EngineMetrics): EngineMetrics {
  const view = vramView(raw, previous);
  const shared = pick(raw, ["vram_shared_mb"]);
  const tflops = pick(raw, ["tflops", "tflops_sustained"]);
  if (view === null && shared === null && tflops === null) return previous;
  return {
    ...previous,
    ...(view ?? {}),
    vram_shared_mb: shared ?? previous.vram_shared_mb,
    tflops: tflops ?? previous.tflops,
    updated_at: Date.now(),
    source: "socket",
  };
}

/**
 * The health's own last VRAM sample (the worker's most recent `vram` event, relayed by the gateway), with the
 * dual view and the OS figure's provenance. Only used before the socket has said anything: a 10 s poll must
 * never overwrite a fresher live reading.
 */
export function readHealthMetrics(
  health: Record<string, unknown>,
  previous: EngineMetrics,
): EngineMetrics {
  if (previous.source === "socket") return previous;
  const view = vramView(health, previous);
  const shared = pick(health, ["vram_shared_mb"]);
  if (view === null && shared === null) return previous;
  return {
    ...previous,
    ...(view ?? {}),
    vram_shared_mb: shared ?? previous.vram_shared_mb,
    updated_at: Date.now(),
    source: "health",
  };
}

/**
 * The two views in one line: "Runtime 409 MB · OS 3570 MB (last sample, 600 s old)". An OS figure nobody
 * measured says so instead of printing a zero as if it were a reading.
 */
export function vramViewsLabel(metrics: EngineMetrics): string {
  const runtime = `${Math.round(metrics.vram_runtime_mb)} MB`;
  if (metrics.vram_os_source === "unavailable") {
    return `Runtime ${runtime} · OS not measured`;
  }
  const os = `${Math.round(metrics.vram_os_mb)} MB`;
  const age =
    metrics.vram_os_source === "last_sample"
      ? ` (last sample${metrics.vram_os_age_s !== null ? `, ${Math.round(metrics.vram_os_age_s)} s old` : ""})`
      : "";
  return `Runtime ${runtime} · OS ${os}${age}`;
}

/**
 * True when the OS view sits more than half a gigabyte above the runtime view: the shape a post-unload worker
 * has (committed segments the runtime no longer counts), which is retention, not a leak. The HUD explains it
 * instead of showing a number that looks like one.
 */
export function vramRetentionSuspected(metrics: EngineMetrics): boolean {
  if (metrics.vram_os_source === "unavailable") return false;
  return metrics.vram_os_mb > metrics.vram_runtime_mb + 512;
}

// -----------------------------------------------------------------------------------------------------------
// What is resident (Z-125)
//
// The worker says when it loads a pipeline (`model_loaded`), when it unloads one after being idle (`idle_unload`,
// Z-034/Z-099) and when it exits so Windows can reclaim the segments it still holds (`worker_idle_exit`, Z-095).
// Those are facts about the process, not about a job, so they live beside the metrics and drive one badge: the
// card in the sidebar says `LOADED`, `UNLOADED (IDLE)` or `WORKER EXITED` instead of leaving the user to guess why
// the next render is slow.
// -----------------------------------------------------------------------------------------------------------

export type ModelLoadState = "unknown" | "loaded" | "unloaded" | "exited";

export interface EngineModelState {
  state: ModelLoadState;
  /** The family the worker named, when it named one. */
  family: string | null;
  /** Seconds the worker had been idle when it unloaded or exited. */
  idleS: number | null;
  /** The event that set this ("model_loaded", "idle_unload", "worker_idle_exit"). */
  event: string | null;
  updated_at: number;
}

export const UNKNOWN_MODEL_STATE: EngineModelState = {
  state: "unknown",
  family: null,
  idleS: null,
  event: null,
  updated_at: 0,
};

/** The state one load event puts the badge in; an event this build does not know leaves it where it was. */
export function readModelState(
  event: { event: string; family: string | null; idleS: number | null } | null | undefined,
  previous: EngineModelState
): EngineModelState {
  if (!event) return previous;
  const state: ModelLoadState | null =
    event.event === "model_loaded"
      ? "loaded"
      : event.event === "idle_unload" || event.event === "manual_unload"
        ? "unloaded"
        : event.event === "worker_idle_exit"
          ? "exited"
          : null;
  if (state === null) return previous;
  return {
    state,
    family: event.family ?? previous.family,
    idleS: event.idleS,
    event: event.event,
    updated_at: Date.now(),
  };
}

export interface ModelBadge {
  /** What the card prints. */
  label: string;
  tone: "loaded" | "idle" | "gone";
  /** One line for the tooltip: what happened and what the next job will do about it. */
  detail: string;
}

/**
 * The card's model badge, or null while nothing has reported. `UNLOADED (IDLE)` is the state that matters: the
 * weights are gone from the card, the next job pays the load again, and the reason is the idle timeout rather
 * than a failure.
 */
export function modelBadgeOf(state: EngineModelState): ModelBadge | null {
  const idle = state.idleS !== null && Number.isFinite(state.idleS) ? ` after ${Math.round(state.idleS)} s idle` : "";
  const family = state.family ?? "The model";
  switch (state.state) {
    case "loaded":
      return {
        label: "LOADED",
        tone: "loaded",
        detail: `${family} is resident; the next job reuses it.`,
      };
    case "unloaded": {
      const isManual = state.event === "manual_unload";
      return {
        label: isManual ? "UNLOADED" : "UNLOADED (IDLE)",
        tone: "idle",
        detail: isManual
          ? `${family} was unloaded manually; the next job loads it again.`
          : `${family} was unloaded${idle}; the next job loads it again.`,
      };
    }
    case "exited":
      return {
        label: "WORKER EXITED",
        tone: "gone",
        detail:
          `The worker exited${idle} so Windows reclaims the segments it still held; the gateway respawns it ` +
          "on the next job.",
      };
    default:
      return null;
  }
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

/**
 * One health read. A gateway that is away and a gateway that never answers are the same thing to every
 * caller here - `{}`, which `refreshHealth` reads as "no answer" and turns into a reset claim - but only
 * the bounded read makes the second one arrive at all: an unbounded `fetch` leaves a hung socket pending
 * forever, so the poll's `await` never returned and the pill kept its last claim on screen (Z-292 c6).
 */
async function readHealth(withCard = false): Promise<Record<string, unknown>> {
  // `?card=1` asks the gateway to read the card (nvidia-smi / sysfs), which only the page's own poll while its tab is in view does
  const read = await boundedFetch(withCard ? "/api/v1/system/health?card=1" : "/api/v1/system/health", {}, HEALTH_TIMEOUT_MS);
  if (read.kind !== "ok" || !read.res.ok) return {};
  try {
    return (await read.res.json()) as Record<string, unknown>;
  } catch {
    return {};
  }
}

async function readSettings(): Promise<EngineSettings> {
  // The settings read carries the same deadline as health. It is awaited beside it, so an unbounded sibling
  // would hold this whole call open after the health bound fired, and the panel would still never load - the
  // bound would be real and invisible.
  const [settingsRead, health] = await Promise.all([
    boundedFetch("/api/v1/settings", {}, HEALTH_TIMEOUT_MS),
    readHealth(),
  ]);
  const settingsRes = settingsRead.kind === "ok" ? settingsRead.res : null;
  const local =
    settingsRes && settingsRes.ok
      ? ((await settingsRes.json().catch(() => ({}))) as Record<string, unknown>)
      : {};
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
/** A health read is open; a tick that lands now is skipped rather than queued. */
let healthInFlight = false;

export const useEngineStore = create<EngineStoreState>()((set, get) => ({
  settings: DEFAULT_ENGINE_SETTINGS,
  hardware: null,
  status: "idle",
  error: null,
  saving: false,
  metrics: EMPTY_ENGINE_METRICS,
  engine: UNKNOWN_ENGINE,
  model: UNKNOWN_MODEL_STATE,
  card: null,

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
    // One read at a time. The poll ticks every 10 s and the read is now bounded at 4 s, so a tick cannot
    // normally land on an open read; the guard makes that true whatever interval a caller passes, instead of
    // stacking a pending request per tick on a socket that never answers.
    if (healthInFlight) return;
    healthInFlight = true;
    try {
      // the card is read only while this tab is in view: a page nobody is looking at never starts the driver's tool
      const inView = typeof document === "undefined" || document.visibilityState !== "hidden";
      const health = await readHealth(inView);
      if (Object.keys(health).length === 0) {
        // the gateway did not answer: say so rather than keep a stale engine claim
        set({ engine: engineIdentity(resolveEngineKind(null)), card: null });
        return;
      }
      set((state) => ({
        hardware: readHardware(health) ?? state.hardware,
        engine: engineIdentity(resolveEngineKind(health)),
        metrics: readHealthMetrics(health, state.metrics),
        card: inView ? parseCard(health.card) : state.card,
      }));
    } finally {
      healthInFlight = false;
    }
  },

  setMemoryProfile: async (id) => {
    // Bounded (Z-300): `saving` is set before the request and cleared in both branches, so an unbounded PUT on a
    // hung gateway left the switches in their saving state for good. A timeout is the same answer as a refusal:
    // the setting did not take, and the panel says so.
    set({ saving: true });
    try {
      const read = await boundedFetch(
        "/api/v1/settings",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ memory_profile: id }),
        },
        SMALL_READ_TIMEOUT_MS
      );
      if (read.kind === "timeout") throw new Error(timeoutSentence("The gateway", read.afterMs));
      if (read.kind === "unreachable") throw new Error(`Gateway unreachable — ${read.reason}`);
      if (!read.res.ok) throw new Error(`gateway refused the profile (${read.res.status})`);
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
      const read = await boundedFetch(
        "/api/v1/settings",
        {
          method: "PUT",
          headers: { "Content-Type": "application/json" },
          body: JSON.stringify({ attention: id }),
        },
        SMALL_READ_TIMEOUT_MS
      );
      if (read.kind === "timeout") throw new Error(timeoutSentence("The gateway", read.afterMs));
      if (read.kind === "unreachable") throw new Error(`Gateway unreachable — ${read.reason}`);
      if (!read.res.ok) throw new Error(`gateway refused the attention backend (${read.res.status})`);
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
      // what is resident rides on the same socket, but is not a step: the model badge follows it (Z-125)
      if (state.loadEvent !== null && state.loadEvent !== previous.loadEvent) {
        set((current) => ({ model: readModelState(state.loadEvent, current.model) }));
      }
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
