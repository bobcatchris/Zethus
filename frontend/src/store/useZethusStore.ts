import { create } from "zustand";
import { mergeProvenance, readProvenance, type ShotProvenance } from "@/lib/engineProvenance";
import { parseJobFeatures, type JobFeatures } from "@/lib/jobFeatures";
import { parsePresetOutcome, type PresetOutcome } from "@/lib/presetOutcome";
import { parseCoreGeometry, type CoreGeometry } from "@/lib/geometryOutcome";
import type { TelemetryPacket } from "@/types/zethus";
import { readGuardStop, type GuardStop } from "@/lib/guardStop";
import { studioStatusOf } from "@/lib/telemetryPhase";
import {
  adoptPacket,
  JOB_CLOCK_IDLE,
  reattachClock,
  stopClock,
  submitClock,
  tookSeconds,
  type JobClock,
} from "@/lib/jobClock";

// Decline HMR so socket-store edits reload cleanly instead of leaving the
// React tree subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Zethus Core live socket client (PRD §6.2 — `/ws/live`).
 *
 * Transport contract:
 * - Text frames: JSON telemetry packets (`event: "step_progress"` etc.).
 *   Field names are normalized from the PRD wire format (`eta_seconds`) into
 *   the shared `TelemetryPacket` contract (`eta_s`).
 * - Binary frames: latent preview images with an 8-byte header
 *   ([0..3] job hash u32 · [4..5] step u16 · [6..7] frame idx u16, little
 *   endian) followed by WebP bytes. Frames are parked on `latentFrame` with a
 *   monotonically increasing `frameVersion` so the Studio Canvas can
 *   subscribe without re-rendering telemetry consumers.
 *
 * The socket auto-reconnects with capped exponential backoff until
 * `disconnect()` is called explicitly.
 */

export type ConnectionState = "connecting" | "open" | "closed" | "error";

export interface LatentFrame {
  jobIdHash: number;
  step: number;
  frameIdx: number;
  blob: Blob;
}

/**
 * Terminal job lifecycle outcome (``job_completed`` / ``job_failed``), kept
 * raw because the normalized TelemetryPacket contract has no media fields.
 * `videoUrl` / `imageUrl` are read from the top-level ``video_url`` /
 * ``image_url`` or ``result.*`` (the worker nests pipeline artifacts in
 * ``result``); a PNG finalize makes the job an image result. `version` is a
 * monotonic bump so effects can depend on the outcome object identity.
 */
export interface JobOutcome {
  jobId: string;
  event: "job_completed" | "job_failed";
  videoUrl: string | null;
  imageUrl: string | null;
  /** True when the job finalized to a PNG still instead of a clip. */
  image: boolean;
  /** What the job did with Prompt+, RGBA and a masked repaint (stills); null when it reported nothing. */
  features: JobFeatures | null;
  /**
   * What the Studio preset did to this run, as the job recorded it (Z-247/Z-248): the word, the recipe's steps,
   * guidance and adapters, and any of the request's own values that stood. Null when the job carried no preset
   * word - every run before Z-248, and every run whose request never had one.
   */
  preset: PresetOutcome | null;
  /**
   * What the core's geometry rule did to the requested size (Z-272): the size asked for, the size served, the
   * family's grid and whether the two differ. Null when the job recorded none - a worker-route job applies the
   * legacy engine's own `size_snap`, and a job that predates Z-272 says nothing at all.
   */
  geometry: CoreGeometry | null;
  /**
   * Pixel size of a result whose size the request did not name, as the job reports it: an upscale (the
   * gateway holds it to its limit) and a repaint (it keeps the painted picture's own size). Null for other jobs.
   */
  resultSize: { width: number; height: number } | null;
  /**
   * Which engine ran the job and where each component ran (Z-119): the terminal event's own report, completed
   * by the route announcement the gateway made before the job started. Null when neither said anything.
   */
  provenance: ShotProvenance | null;
  error: string | null;
  /**
   * The code the gateway stamped on a failed job's terminal event: `NATIVE_CORE_DISCONNECTED` when the core dropped
   * the job (`failure_code` in backend/app/ws/telemetry.py). Null when the event carried none. The failure
   * classifier reads it before it reads the words (lib/coreDisconnect.ts).
   */
  code: string | null;
  /**
   * Seconds from the click to the terminal event for a job this page submitted (the shot keeps it, owner msg-35); null for a
   * job it only watched, for a failure, and when no clock ran.
   */
  tookS: number | null;
  version: number;
}

/**
 * The gateway's last routing decision (`route_selected`, emitted before the job runs). Kept with the job id it
 * belongs to so the stage can attribute it to exactly the shot that was dispatched, and versioned so an effect
 * can depend on the announcement's identity rather than on a mutable object.
 */
export interface RouteAnnouncement {
  jobId: string;
  provenance: ShotProvenance | null;
  version: number;
}

/** Rolling iteration-time history (s/it) feeding the HUD sparkline. */
export const MAX_STEP_HISTORY = 240;

/**
 * A worker event about what is resident in the engine rather than about a step: the pipeline loading, the idle
 * unload (Z-034/Z-099) and the idle exit (Z-095). Kept apart from `telemetry` because none of them is a progress
 * report - a `idle_unload` arriving mid-HUD must not reset the step counter, and the HUD's model badge is the only
 * thing that reads it.
 */
export interface EngineLoadEvent {
  event: "model_loaded" | "idle_unload" | "worker_idle_exit";
  /** The family the worker named, when it named one. */
  family: string | null;
  /** Seconds the worker had been idle (the unload and the exit both say). */
  idleS: number | null;
  /** Monotonic bump so an effect can depend on the event's identity. */
  version: number;
}

interface ZethusState {
  connection: ConnectionState;
  telemetry: TelemetryPacket | null;
  stepTimes: number[];
  teacacheSkips: number;
  latentFrame: LatentFrame | null;
  frameVersion: number;
  jobOutcome: JobOutcome | null;
  /**
   * Z-650: the last COMPLETED generation's own seconds (`wall_s` of a `job_completed`, the worker's lifetime span for
   * the job). A failed or cancelled job does not replace it, so the status box beside Unload GPU keeps the last one.
   */
  lastGenerationSeconds: number | null;
  /** The last routing decision the gateway announced, with the job it belongs to (Z-119). */
  route: RouteAnnouncement | null;
  /** The last load/unload/exit event the worker emitted (Z-099 / Z-125). */
  loadEvent: EngineLoadEvent | null;
  /**
   * The last guard stop the worker reported (Z-307): the job id, the reason and whose counter breached. Held
   * until the Studio patches the shot it belongs to, then cleared, so the reason cannot outlive its job.
   */
  guardStop: GuardStop | null;
  /**
   * When the last packet of any kind arrived (ms, `Date.now()`), or null before the wire ever spoke (Z-341).
   *
   * Every event counts, the 1 Hz `vram` sample included: that sample is the heartbeat a silent socket stops.
   * The stage's stall timer reads this, so a render whose wire died stops saying "generating" with nothing
   * moving, and says what happened instead.
   */
  lastPacketAt: number | null;
  /**
   * The clock the stage reads as the render's elapsed time (Z-346).
   *
   * A start stamp, not a counter: `lastPacketAt` measures silence (Z-341), this measures the job. Written by a
   * submit (`dispatchGenerate`), by a re-attach (the first packet after one, `lib/reattachRun`), and frozen by
   * the terminal event. `lib/jobClock.ts` owns the arithmetic and says what each stamp was measured from.
   */
  jobClock: JobClock;
  /** Stamp a submit. Called by `dispatchGenerate` before the request leaves, so the queue wait is counted. */
  startJobClock: () => void;
  /** Point the clock at a job this page re-attached to; its start is the next packet, not this call. */
  reattachJobClock: (jobId: string) => void;
  /** Drop the held guard stop once its shot carries it (or when no shot on the stage owns that job). */
  clearGuardStop: () => void;
  connect: () => void;
  disconnect: () => void;
  ingestPacket: (packet: TelemetryPacket) => void;
  /** Route one raw worker event: only some of them describe the run itself. */
  ingestEvent: (raw: Record<string, unknown>) => void;
  ingestFrame: (frame: LatentFrame) => void;
  recordJobOutcome: (raw: Record<string, unknown>) => void;
  setConnection: (state: ConnectionState) => void;
}

export function resolveWebSocketUrl(): string {
  const envUrl = import.meta.env.VITE_ZETHUS_WS_URL;
  if (envUrl) return envUrl;
  if (typeof window === "undefined") return "ws://127.0.0.1:31100/ws/live";
  const proto = window.location.protocol === "https:" ? "wss:" : "ws:";
  return `${proto}//${window.location.host}/ws/live`;
}

/**
 * The worker events that end a worker process: an idle exit (`worker_idle_exit`), a stop (`worker_stopped`) and the
 * gateway's word when the worker's queue ends (`worker_gone`: a crash, or a release that ends the process). Z-663.
 */
export const WORKER_END_EVENTS: ReadonlySet<string> = new Set(["worker_idle_exit", "worker_stopped", "worker_gone"]);

/**
 * The telemetry a worker's end leaves behind (Z-663). The process is gone, so the runtime, OS and shared views read
 * zero and the OS view reads `unavailable` (the pill's flyout says "not measured"): never the last `live` sample,
 * which the socket path kept on the pill for as long as the page stayed open. The job's own fields are kept.
 */
export function workerEndedVram(current: TelemetryPacket): TelemetryPacket {
  return {
    ...current,
    vram_dedicated_mb: 0,
    vram_shared_mb: 0,
    vram_dedicated_runtime_mb: 0,
    vram_dedicated_os_mb: 0,
    vram_dedicated_used_mb: 0,
    vram_dedicated_os_source: "unavailable",
  };
}

const num = (v: unknown): number =>
  typeof v === "number" && Number.isFinite(v) ? v : 0;

/** A reading that is only carried when the wire really sent one (0 is a reading, absent is not). */
const optNum = (v: unknown): number | undefined =>
  typeof v === "number" && Number.isFinite(v) ? v : undefined;

/**
 * Normalize a raw JSON wire packet into the TelemetryPacket contract.
 *
 * The dual-view memory readings (Z-089 / Z-122) ride along only when the wire carries them: `vram_dedicated_mb`
 * is the runtime's own view, `vram_dedicated_os_mb` the OS commit, and `vram_dedicated_os_sampled` says whether
 * the counter was ever read (a 0.0 before the first sample is not a measurement). Absent keys stay absent, so a
 * gateway that publishes neither cannot make the HUD print a zero as if it were a reading.
 */
export function normalizeTelemetryPacket(raw: Record<string, unknown>): TelemetryPacket {
  const event = typeof raw.event === "string" ? raw.event : "";
  // The engine's phase word is not the Studio's (the core stamps `denoise`, `cold_load`, `vae_decode`):
  // `studioStatusOf` is the one place that turns one into the other, so a core job reads as running here.
  const status = studioStatusOf(raw.status, event);
  const packet: TelemetryPacket = {
    job_id: typeof raw.job_id === "string" ? raw.job_id : "",
    status,
    step: num(raw.step),
    total_steps: num(raw.total_steps),
    step_time_s: num(raw.step_time_s),
    denoise_elapsed_s: num(raw.denoise_elapsed_s),
    eta_s: num(raw.eta_s !== undefined ? raw.eta_s : raw.eta_seconds),
    tflops_sustained: num(raw.tflops_sustained),
    teacache_skipped: raw.teacache_skipped === true,
    vram_dedicated_mb: num(raw.vram_dedicated_mb),
    vram_shared_mb: num(raw.vram_shared_mb),
    cu_occupancy_pct: num(raw.cu_occupancy_pct),
    gpu_temp_c: num(raw.gpu_temp_c),
  };
  const runtime = optNum(raw.vram_dedicated_runtime_mb);
  if (runtime !== undefined) packet.vram_dedicated_runtime_mb = runtime;
  const os = optNum(raw.vram_dedicated_os_mb);
  if (os !== undefined) packet.vram_dedicated_os_mb = os;
  const effective = optNum(raw.vram_dedicated_used_mb) ?? optNum(raw.vram_dedicated_effective_mb);
  if (effective !== undefined) packet.vram_dedicated_used_mb = effective;
  if (typeof raw.vram_dedicated_os_source === "string") {
    packet.vram_dedicated_os_source = raw.vram_dedicated_os_source;
  } else if (typeof raw.vram_dedicated_os_sampled === "boolean") {
    // a live packet's OS reading is a measurement taken now, or none was ever taken
    packet.vram_dedicated_os_source = raw.vram_dedicated_os_sampled ? "live" : "unavailable";
  }
  // Z-132's attention stamps: every event carries the chosen mode, `job_started` also the resolved backend.
  // Absent keys stay absent, so the receipt can tell "veda" from "nobody said".
  if (typeof raw.attention === "string" && raw.attention.trim() !== "") {
    packet.attention = raw.attention.trim().toLowerCase();
  }
  if (typeof raw.attention_resolved === "string" && raw.attention_resolved.trim() !== "") {
    packet.attention_resolved = raw.attention_resolved.trim().toLowerCase();
  }
  // Z-341: the pass a packet belongs to. `step` and `total_steps` restart per pass (engine_bridge.py:1917-1920),
  // so these two are what let the stage accumulate a whole-job bar instead of dividing by a denominator that
  // changes under it. Absent keys stay absent: a wire that names no pass is read by its counter restarting.
  if (typeof raw.phase === "string" && raw.phase.trim() !== "") packet.phase = raw.phase.trim();
  const passNo = optNum(raw.pass_no);
  if (passNo !== undefined && passNo > 0) packet.pass_no = passNo;
  return packet;
}

/** Decode an 8-byte latent preview header + WebP payload (PRD §6.2). */
export function decodeLatentFrame(data: ArrayBuffer): LatentFrame | null {
  if (data.byteLength <= 8) return null;
  const view = new DataView(data);
  return {
    jobIdHash: view.getUint32(0, true),
    step: view.getUint16(4, true),
    frameIdx: view.getUint16(6, true),
    blob: new Blob([data.slice(8)], { type: "image/webp" }),
  };
}

// Socket lifecycle lives outside reactive state to avoid re-render churn.
let socket: WebSocket | null = null;
let reconnectTimer: ReturnType<typeof setTimeout> | null = null;
let reconnectAttempts = 0;
let manualClose = false;
let lastStep = -1;

const RECONNECT_BASE_MS = 1000;
const RECONNECT_MAX_MS = 15000;

export const useZethusStore = create<ZethusState>()((set, get) => ({
  connection: "closed",
  telemetry: null,
  stepTimes: [],
  teacacheSkips: 0,
  latentFrame: null,
  frameVersion: 0,
  jobOutcome: null,
  lastGenerationSeconds: null,
  route: null,
  loadEvent: null,
  guardStop: null,
  lastPacketAt: null,
  jobClock: JOB_CLOCK_IDLE,

  startJobClock: () => set({ jobClock: submitClock(Date.now()) }),

  reattachJobClock: (jobId) => set({ jobClock: reattachClock(jobId) }),

  clearGuardStop: () => set({ guardStop: null }),

  connect: () => {
    if (
      typeof window === "undefined" ||
      (socket !== null && socket.readyState <= WebSocket.OPEN)
    ) {
      return; // already connecting or open
    }
    manualClose = false;
    set({ connection: "connecting" });

    const ws = new WebSocket(resolveWebSocketUrl());
    ws.binaryType = "arraybuffer";
    socket = ws;

    ws.onopen = () => {
      reconnectAttempts = 0;
      // A fresh socket starts its own silence clock: the gap across a reconnect is not a stall, and the previous
      // connection's last packet is no longer evidence about this one (Z-341).
      if (socket === ws) set({ connection: "open", lastPacketAt: null });
    };

    ws.onmessage = (event: MessageEvent) => {
      if (typeof event.data === "string") {
        try {
          get().ingestEvent(JSON.parse(event.data) as Record<string, unknown>);
        } catch {
          /* malformed JSON — ignore the frame */
        }
        return;
      }
      const frame =
        event.data instanceof ArrayBuffer
          ? decodeLatentFrame(event.data)
          : null;
      if (frame) get().ingestFrame(frame);
    };

    ws.onclose = () => {
      if (socket === ws) socket = null;
      if (manualClose) {
        set({ connection: "closed" });
        return;
      }
      set({ connection: "closed" });
      scheduleReconnect();
    };

    ws.onerror = () => {
      if (socket === ws) set({ connection: "error" });
      // onclose fires after onerror; reconnection is driven there.
    };
  },

  disconnect: () => {
    manualClose = true;
    if (reconnectTimer !== null) {
      clearTimeout(reconnectTimer);
      reconnectTimer = null;
    }
    reconnectAttempts = 0;
    if (socket !== null) {
      const s = socket;
      socket = null;
      if (s.readyState === WebSocket.CONNECTING) {
        // Closing while CONNECTING triggers browser error:
        // "WebSocket is closed before the connection is established"
        // Wait until handshake completes to close cleanly.
        s.onopen = () => {
          try {
            s.close();
          } catch {
            /* ignore */
          }
        };
        s.onerror = () => {
          /* ignore error on intentional abort */
        };
      } else {
        s.close();
      }
    }
    set({ connection: "closed" });
  },

  ingestPacket: (packet) => {
    const patch: Partial<TelemetryPacket> = { ...packet };
    if (patch.job_id === "" && get().telemetry) {
      patch.job_id = get().telemetry?.job_id ?? "";
    }

    // One history sample per completed step keeps the sparkline honest even
    // if the backend pushes multiple packets per step.
    let stepTimes = get().stepTimes;
    let teacacheSkips = get().teacacheSkips;
    // Only diffusion steps belong in the history. The legacy path stamps `step_time_s` on every `step_progress`,
    // the text-encode and VAE-decode chunks included (`engine_bridge.py:1916` emits them with their own `status`),
    // so counting those made a 4-step run's s/step a median of 14 samples (Z-247). A packet that names no status
    // is a diffusion step - the worker's own emitter sends none (`worker.py:494`).
    const isDiffusionStep = packet.status === "denoising";
    if (isDiffusionStep && packet.step !== lastStep) {
      lastStep = packet.step;
      if (packet.step_time_s > 0) {
        stepTimes = [...stepTimes, packet.step_time_s].slice(-MAX_STEP_HISTORY);
      }
      if (packet.teacache_skipped) teacacheSkips += 1;
    }

    set({ telemetry: patch as TelemetryPacket, stepTimes, teacacheSkips, lastPacketAt: Date.now() });
  },

  ingestEvent: (raw) => {
    // Any event is a heartbeat, including the 1 Hz `vram` sample that carries no step: the stall timer's clock is
    // the wire speaking at all, not a step arriving (Z-341).
    set({ lastPacketAt: Date.now() });
    // Z-346: the clock starts itself on the first packet that names a job. Every event goes through here, so a
    // job this page submitted, a job it re-attached to and a job it met cold all get their start from the same
    // place; `adoptPacket` returns the same object when there is nothing to do, so a 1 Hz heartbeat does not
    // re-render every clock subscriber once a second.
    const speakingJob = typeof raw.job_id === "string" ? raw.job_id : "";
    if (speakingJob !== "") {
      const clock = adoptPacket(get().jobClock, speakingJob, Date.now());
      if (clock !== get().jobClock) set({ jobClock: clock });
    }
    // The worker multiplexes unrelated events on one socket. A 1 Hz `vram` sample carries no step or
    // status, so letting it through `ingestPacket` would snap a running job back to idle/0 of 0 every
    // second; it only refreshes the memory readings. Lifecycle events set the run state explicitly.
    const settle = (status: TelemetryPacket["status"]) => {
      const current = get().telemetry ?? normalizeTelemetryPacket({});
      set({
        telemetry: {
          ...current,
          job_id: typeof raw.job_id === "string" ? raw.job_id : current.job_id,
          status,
          eta_s: 0,
        },
        // Z-346: the clock stops where the job did. Frozen, not cleared - the stage keeps the finished shot, so
        // the duration it took stays readable beside it.
        jobClock: stopClock(get().jobClock, Date.now()),
      });
    };
    // Z-663: a worker that ended takes its figures with it. The engine store's reader follows this telemetry, so a
    // cleared packet clears the pill; a later settle then cannot carry the last live sample back onto it.
    const endedWorker = get().telemetry;
    if (endedWorker !== null && WORKER_END_EVENTS.has(String(raw.event))) {
      set({ telemetry: workerEndedVram(endedWorker) });
    }
    switch (raw.event) {
      case "step_progress":
        get().ingestPacket(normalizeTelemetryPacket(raw));
        break;
      case "vram":
      case "vram_violation": {
        // Z-307: the guard's reason is the ONLY evidence that the `job_cancelled` which follows was the guard's
        // doing - that event carries no reason and no code. Kept by job id before the telemetry guard below,
        // because a reading with no HUD behind it still names a job that was stopped.
        const guardStop = readGuardStop(raw);
        if (guardStop !== null) set({ guardStop });
        const current = get().telemetry;
        if (current === null) break;
        const normalized = normalizeTelemetryPacket(raw);
        set({
          telemetry: {
            ...current,
            vram_dedicated_mb: normalized.vram_dedicated_mb,
            vram_shared_mb: normalized.vram_shared_mb,
            // the dual view rides along when the packet carries it (Z-122); absent keys are left as they were
            ...(normalized.vram_dedicated_runtime_mb !== undefined
              ? { vram_dedicated_runtime_mb: normalized.vram_dedicated_runtime_mb }
              : {}),
            ...(normalized.vram_dedicated_os_mb !== undefined
              ? { vram_dedicated_os_mb: normalized.vram_dedicated_os_mb }
              : {}),
            ...(normalized.vram_dedicated_used_mb !== undefined
              ? { vram_dedicated_used_mb: normalized.vram_dedicated_used_mb }
              : {}),
            ...(normalized.vram_dedicated_os_source !== undefined
              ? { vram_dedicated_os_source: normalized.vram_dedicated_os_source }
              : {}),
          },
        });
        break;
      }
      case "route_selected": {
        // The gateway's routing decision, announced before the job runs (Z-119). It replaces the previous
        // announcement outright: carrying one job's components onto the next would invent a split.
        const provenance = readProvenance(raw);
        set((state) => ({
          route: {
            jobId: typeof raw.job_id === "string" ? raw.job_id : "",
            provenance,
            version: (state.route?.version ?? 0) + 1,
          },
        }));
        break;
      }
      case "model_loaded":
      case "idle_unload":
      case "worker_idle_exit": {
        // What is resident, not how far the job got: the HUD's model badge reads this, and the step counter is
        // left alone. A `model_loaded` before the first packet still seeds an idle HUD, as it always did.
        if (get().telemetry === null) get().ingestPacket(normalizeTelemetryPacket(raw));
        set((state) => ({
          loadEvent: {
            event: raw.event as EngineLoadEvent["event"],
            family: typeof raw.family === "string" && raw.family !== "" ? raw.family : null,
            idleS: optNum(raw.idle_s) ?? null,
            version: (state.loadEvent?.version ?? 0) + 1,
          },
        }));
        break;
      }
      case "job_started":
        // A new job's step history starts empty: the receipt's converged s/step (Z-134) and the HUD sparkline
        // must not mix one run's steps into the next, and the step guard has to see step 0 as a new step.
        lastStep = -1;
        set({ stepTimes: [] });
        get().ingestPacket({ ...normalizeTelemetryPacket(raw), status: "loading" });
        break;
      case "job_completed":
        get().recordJobOutcome(raw);
        settle("complete");
        break;
      case "job_failed":
        get().recordJobOutcome(raw);
        settle("error");
        break;
      case "job_cancelled":
      case "job_rejected":
        settle("idle");
        break;
      default:
        // snapshot / worker_ready / pong ...: they only seed an idle HUD before the first job.
        if (get().telemetry === null) get().ingestPacket(normalizeTelemetryPacket(raw));
    }
  },

  ingestFrame: (frame) => {
    set((state) => ({
      latentFrame: frame,
      frameVersion: state.frameVersion + 1,
      // a preview frame is the wire speaking too (Z-341)
      lastPacketAt: Date.now(),
    }));
  },

  recordJobOutcome: (raw) => {
    const result =
      typeof raw.result === "object" && raw.result !== null
        ? (raw.result as Record<string, unknown>)
        : {};
    const videoUrlRaw = raw.video_url ?? result.video_url;
    const videoUrl =
      typeof videoUrlRaw === "string" && videoUrlRaw.length > 0
        ? videoUrlRaw
        : null;
    const imageUrlRaw = raw.image_url ?? result.image_url;
    const imageUrl =
      videoUrl === null &&
      typeof imageUrlRaw === "string" &&
      imageUrlRaw.length > 0
        ? imageUrlRaw
        : null;
    const codecRaw = raw.codec ?? result.codec;
    const codec = typeof codecRaw === "string" ? codecRaw : "";
    const features = parseJobFeatures(raw.features ?? result.features);
    // Z-247: the preset expansion is stamped on the result by both routes (`stamp_preset_record`), and read the
    // same way as the other result-borne fields - the top-level key first, since a job record may lift it.
    const preset = parsePresetOutcome(raw.preset ?? result.preset);
    // Z-272: the core's geometry rule is stamped on the result by the dispatch (`stamp_geometry_record`), read
    // the same way as the other result-borne fields - the top-level key first, since a job record may lift it.
    const geometry = parseCoreGeometry(raw.geometry ?? result.geometry);
    const width = Number(result.width);
    const height = Number(result.height);
    const resultSize =
      (result.mode === "fast4x" || features?.inpaintApplied === true || result.outpaint_applied === true) &&
      width > 0 &&
      height > 0
        ? { width, height }
        : null;
    const jobId = typeof raw.job_id === "string" ? raw.job_id : "";
    // The terminal event reports the mode and the component routes the core used; the announcement made before
    // the job started may have named the reason and the route the event does not repeat. The later word wins
    // field by field, and only an announcement for this same job is allowed to contribute (Z-119).
    const announced = get().route;
    const announcedProvenance =
      announced !== null && (jobId === "" || announced.jobId === "" || announced.jobId === jobId)
        ? announced.provenance
        : null;
    // Z-650: only a completed job's own lifetime is a generation time; the worker's span, never a wall clock here
    const wall = raw.wall_s;
    const completedSeconds =
      raw.event !== "job_failed" && typeof wall === "number" && Number.isFinite(wall) && wall >= 0 ? wall : null;
    set((state) => ({
      ...(completedSeconds !== null ? { lastGenerationSeconds: completedSeconds } : {}),
      jobOutcome: {
        jobId,
        event: raw.event === "job_failed" ? "job_failed" : "job_completed",
        videoUrl,
        imageUrl,
        image: codec === "png" || (videoUrl === null && imageUrl !== null),
        features,
        preset,
        geometry,
        resultSize,
        provenance: mergeProvenance(announcedProvenance, readProvenance(raw)),
        error: typeof raw.error === "string" ? raw.error : null,
        code: typeof raw.code === "string" ? raw.code : null,

        tookS: raw.event === "job_failed" ? null : tookSeconds(get().jobClock, jobId, Date.now()),
        version: (state.jobOutcome?.version ?? 0) + 1,
      },
    }));
  },

  setConnection: (next) => set({ connection: next }),
}));

function scheduleReconnect() {
  if (reconnectTimer !== null || manualClose) return;
  const delay = Math.min(
    RECONNECT_BASE_MS * 2 ** reconnectAttempts,
    RECONNECT_MAX_MS
  );
  reconnectAttempts += 1;
  reconnectTimer = setTimeout(() => {
    reconnectTimer = null;
    useZethusStore.getState().connect();
  }, delay);
}
