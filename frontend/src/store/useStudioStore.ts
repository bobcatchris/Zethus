import { create } from "zustand";
import { createJSONStorage, persist } from "zustand/middleware";
import { debouncedStorage } from "@/lib/debouncedStorage";
import type { ExecutionMode } from "@/lib/engineProvenance";
import type { AttentionNote, ShotTiming } from "@/lib/shotTiming";
import type { PresetOutcome } from "@/lib/presetOutcome";
import type { CoreGeometry } from "@/lib/geometryOutcome";
import { focusPrompt } from "@/lib/promptFocus";
import {
  cleanName,
  liveSession,
  newSessionId,
  readStored,
  saveSession,
  toStored,
  type Session,
  type StoredStudio,
} from "@/lib/sessions";
import { useComposerStore } from "@/store/useComposerStore";
import { useRackStore } from "@/store/useRackStore";
import { useSettingsStore } from "@/store/useSettingsStore";
import type { BatchShot } from "@/lib/batchManifest";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Linear session model.
 *
 * The studio runs as a single linear history of generated shots: every
 * generation (text-to-video, animate-from-still, masked inpaint) appends one
 * item, and branching from an item records its parent. The active item is the
 * single selection source of truth — the Stage shows it large, the Timeline
 * highlights it, and the inspector morphs its primary action around it.
 *
 * Sessions: the shots on the stage belong to one session (`sessionId`). "+ New"
 * (`newSession`) saves them when there are any and starts a clean session; the
 * saved ones (`sessions`, newest first) can be opened again, renamed and
 * deleted from the sidebar. Everything is kept in the browser's local storage
 * (`zethus-sessions`), cut down to what can come back after a page load
 * (`lib/sessions.ts`).
 */
export interface StudioItem {
  id: string;
  type: "image" | "video";
  /** Rendered media (video URL, image URL, or data URL). Empty while pending. */
  url: string;
  /** Small poster/thumbnail; falls back to url when empty. */
  thumbnailUrl: string;
  prompt: string;
  negativePrompt?: string;
  seed: number;
  aspectRatio: string;
  /** Exact pixel shape of the rendered media when it is known (still-image runs). */
  width?: number;
  height?: number;
  /** Checkpoint that rendered the item; Regenerate reuses it. */
  modelId?: string;
  /** Clip length the run asked for, in frames (video; Regenerate repeats it). */
  frames?: number;
  /** Still-image options the run used (Regenerate repeats them). */
  promptEnhancer?: boolean;
  rgba?: boolean;
  /** What Prompt+ wrote in place of `prompt` for this render (the prompt stays as typed). */
  promptUsed?: string;
  /** How long that rewrite took, in seconds, as the engine timed it (absent when the job did not say). */
  promptEnhancerSeconds?: number;
  /** Seconds the render took, from the click to the finished clip (kept on the shot so it stays readable; absent on older shots and on a re-attached job). */
  tookS?: number;
  /** What the job had to say about the optional features it was asked for. */
  notes?: string[];
  /**
   * What a Studio preset did to this render, as the job recorded it (Z-247). Kept on the shot so the receipt can
   * name the recipe it ran - and the request's own values that stood - after the job has finished and the store's
   * outcome has moved on to the next one.
   */
  preset?: PresetOutcome;
  /**
   * What the core's geometry rule did to this render's size (Z-272). Kept on the shot for the same reason as the
   * preset: the receipt has to name the size that was served after the store's outcome has moved on.
   */
  geometry?: CoreGeometry;
  cameraMotion?: string;
  /** Custom export filename stem (Z-382). Sanitized upon export/download. */
  customFilename?: string;
  filename?: string;
  /** Post-processing parameters applied or requested for this item (Z-382). */
  postProcessing?: {
    grain?: {
      intensity: number;
      saturation: number;
    };
  };
  /** Item this one was branched from (animate / inpaint / continue / upscale). */
  parentId?: string;
  /** Set on an enlargement of `parentId`: its size is the enlarged picture's (never a shape to render at),
   *  and Regenerate repeats the enlargement instead of rendering from the prompt. Set to "inpaint" on a
   *  repaint of `parentId`'s picture (see `inpaint`): its size is that picture's, and Regenerate redraws the
   *  same painted area again under a new seed. */
  action?: "upscale" | "inpaint";
  /** The factor an enlargement was asked for (2 or 4 for a still, 2 for a clip), so Regenerate repeats it. */
  scale?: number;
  /** What a repaint was made from: the picture that was painted over and the mask painted on it
   *  (a PNG data URL, white = redraw). Kept so Regenerate can repeat the repaint. */
  inpaint?: { baseUrl: string; maskPng: string };
  /** In the gateway's own words, why it refused to start this item's job (unset when it did not refuse). */
  failure?: string;
  /**
   * Why the shot failed, when it was not an ordinary refusal: "core_disconnect" is a job the native core dropped
   * mid-render (Z-125, Z-100's `job_failed`), which the stage answers with a Retry Shot banner rather than the
   * plain failure face. "reattach_unknown" is a page load that could not get an answer about the job it left
   * behind (Z-300), which the stage answers by asking again rather than by claiming an outcome. "busy" is a 409
   * - another job holds the lock, so nothing was rendered (Z-310) - and "vram_violation" is a job the runtime
   * spill guard stopped (Z-307); both get a neutral face whose wording lives in `lib/failureFace.ts`. Unset for
   * every other failure.
   */
  failureKind?: "core_disconnect" | "reattach_unknown" | "busy" | "vram_violation" | "engine_failure";
  /**
   * Gateway job id this shot was dispatched under, kept while it renders and while it reads as interrupted, so
   * a page load can ask the gateway what became of the job (Z-043, `lib/reattach.ts`). Dropped once the shot is
   * finished or stopped.
   */
  jobId?: string;
  /**
   * How this shot ran (Z-119): "native" on the core, "hybrid" with part of the pipeline on the Python
   * compatibility path, "legacy" entirely on the Python worker. Unset until the gateway says; a shot with no
   * provenance shows no pill rather than a guess.
   */
  executionMode?: ExecutionMode;
  /** The gateway's own words for why the route was chosen (`route_selected`'s `reason`). */
  routeReason?: string;
  /** Component name -> where it ran ("native", "python_compatibility", ...), as the core reported it. */
  componentRoutes?: Record<string, string>;
  /** Kernel ids the core reported for this shot. */
  kernelIds?: string[];
  /**
   * What the run cost (Z-134): the phase breakdown the job reported and the converged step time. Absent on a
   * shot whose job reported no timing, and the receipt then shows no timing line at all.
   */
  timing?: ShotTiming;
  /** The attention backend the family really used, as the worker resolved it (Z-132 / Z-134). */
  attentionResolved?: string;
  /** Why `auto` chose it, in the core's own words (Z-126), when it declined the sparse path. */
  attentionNote?: AttentionNote;
  /** "cancelled": stopped on purpose (the Stop control), which is not a failure and keeps the prompt. */
  status: "idle" | "generating" | "completed" | "error" | "cancelled";
  step?: number;
  totalSteps?: number;
}

export type StudioItemType = StudioItem["type"];
export type StudioItemStatus = StudioItem["status"];

/** Fresh item id ("studio_" + random suffix). */
export function newStudioItemId(): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return `studio_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `studio_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

/** Random 31-bit seed so every shot is independently reproducible. */
export function randomSeed(): number {
  return Math.floor(Math.random() * 2 ** 31);
}

/**
 * The batch in flight (Z-381): its shots, the one being sent, and the sentence it stopped with. A batch holds no
 * second dispatch path - every shot goes through the same single-job door in order - so this is only what the
 * stage has to say while the queue works.
 */
export interface StudioBatch {
  shots: BatchShot[];
  /** 1-based position of the shot in flight. */
  index: number;
  total: number;
  /** The words the batch stopped with; null while it runs and after a clean finish. */
  sentence: string | null;
}

interface StudioStoreState {
  /** The session on the stage. */
  sessionId: string;
  /** What the user called it; empty = titled from its first prompt (`sessionTitle`). */
  sessionName: string;
  sessionCreatedAt: number;
  items: StudioItem[];
  activeItemId: string | null;
  /** The other sessions, newest first. The one on the stage is not in here. */
  sessions: Session[];
  /** The batch queue in flight, or null (M1-381: one shot at a time, in order). */
  batch: StudioBatch | null;
  /** Open a batch: its shots and the first position. Nothing is dispatched here. */
  startBatch: (shots: BatchShot[]) => void;
  /** Move the queue to a shot (1-based). */
  setBatchPosition: (index: number) => void;
  /** End the batch with its own sentence (the guard's, the stop's, or the finish line). */
  haltBatch: (sentence: string) => void;
  /** Take the strip off the stage; a running queue is left alone. */
  clearBatch: () => void;

  selectItem: (id: string) => void;
  addItem: (item: StudioItem) => void;
  removeItem: (id: string) => void;
  /** Patch one item (progress ticks, status flips, media landing), in whichever session holds it. */
  updateItem: (id: string, patch: Partial<StudioItem>) => void;
  /** An item of the session on the stage or of a saved one. */
  itemById: (id: string) => StudioItem | undefined;
  /**
   * Branch a fresh item off the active one (animate a still, continue a shot,
   * masked regeneration): inherits prompt and aspect, records the parent, and
   * selects the branch. Returns null when nothing is active.
   */
  createBranchFromActive: (
    type: StudioItemType,
    cameraMotion?: string
  ) => StudioItem | null;

  /**
   * "+ New". Saves the shots on the stage when there are any (an empty session is dropped, so clicking twice
   * never piles up empty ones), mints a new `sessionId` with no shots and nothing active, clears the reference
   * still, and, when the old session had shots, the prompt and the negative prompt. Model, aspect, quality
   * tier, clip length and steps stay. The cursor goes into the prompt. Nothing is sent to the gateway: the
   * resident model weights are not touched.
   */
  newSession: () => void;
  /** Put a saved session on the stage (the one that was there is saved first, when it has shots). */
  openSession: (id: string) => void;
  renameSession: (id: string, name: string) => void;
  /** Remove a session from the studio (the files in outputs/ stay). Deleting the one on the stage starts a clean one. */
  deleteSession: (id: string) => void;
}

/** What leaves the composer when the stage's session does: the reference still, and the texts of a used session. */
function resetWorkspace(clearTexts: boolean): void {
  useComposerStore.getState().setConditioning(null);
  // the conditioning rack's last frame and control clip belong to the session that just left
  useRackStore.getState().clear();
  if (clearTexts) {
    useComposerStore.getState().setPrompt("");
    useSettingsStore.getState().setNegativePrompt("");
  }
}

export const useStudioStore = create<StudioStoreState>()(
  persist(
    (set, get) => ({
      sessionId: newSessionId(),
      sessionName: "",
      sessionCreatedAt: Date.now(),
      items: [],
      activeItemId: null,
      sessions: [],
      batch: null,

      startBatch: (shots) =>
        set({ batch: { shots: [...shots], index: shots.length > 0 ? 1 : 0, total: shots.length, sentence: null } }),

      setBatchPosition: (index) =>
        set((state) =>
          state.batch === null
            ? state
            : { batch: { ...state.batch, index: Math.min(Math.max(1, Math.round(index)), state.batch.total) } }
        ),

      haltBatch: (sentence) =>
        set((state) => (state.batch === null ? state : { batch: { ...state.batch, sentence } })),

      clearBatch: () => set({ batch: null }),

      selectItem: (id) => {
        if (get().items.some((item) => item.id === id)) {
          set({ activeItemId: id });
        }
      },

      // New content becomes the focus of the session.
      addItem: (item) =>
        set((state) => ({ items: [...state.items, item], activeItemId: item.id })),

      removeItem: (id) =>
        set((state) => {
          const index = state.items.findIndex((item) => item.id === id);
          if (index === -1) return state;
          const items = state.items.filter((item) => item.id !== id);
          const activeItemId =
            state.activeItemId === id
              ? (items[Math.max(0, index - 1)]?.id ?? null)
              : state.activeItemId;
          return { items, activeItemId };
        }),

      updateItem: (id, patch) =>
        set((state) => {
          if (state.items.some((item) => item.id === id)) {
            return {
              items: state.items.map((item) =>
                item.id === id ? { ...item, ...patch } : item
              ),
            };
          }
          // a render that was started in another session lands in that session
          const at = state.sessions.findIndex((session) =>
            session.items.some((item) => item.id === id)
          );
          if (at === -1) return state;
          const sessions = state.sessions.slice();
          sessions[at] = {
            ...sessions[at],
            items: sessions[at].items.map((item) =>
              item.id === id ? { ...item, ...patch } : item
            ),
          };
          return { sessions };
        }),

      itemById: (id) => {
        const { items, sessions } = get();
        const live = items.find((item) => item.id === id);
        if (live) return live;
        for (const session of sessions) {
          const found = session.items.find((item) => item.id === id);
          if (found) return found;
        }
        return undefined;
      },

      createBranchFromActive: (type, cameraMotion) => {
        const { items, activeItemId } = get();
        const parent = items.find((item) => item.id === activeItemId);
        if (!parent) return null;
        const branch: StudioItem = {
          id: newStudioItemId(),
          type,
          url: "",
          thumbnailUrl: "",
          prompt: parent.prompt,
          ...(parent.negativePrompt !== undefined
            ? { negativePrompt: parent.negativePrompt }
            : {}),
          seed: randomSeed(),
          aspectRatio: parent.aspectRatio,
          ...(cameraMotion !== undefined ? { cameraMotion } : {}),
          parentId: parent.id,
          status: "idle",
        };
        set((state) => ({ items: [...state.items, branch], activeItemId: branch.id }));
        return branch;
      },

      newSession: () => {
        const state = get();
        const hadShots = state.items.length > 0;
        const now = Date.now();
        set({
          ...(hadShots
            ? { sessions: saveSession(state.sessions, liveSession(state, now)) }
            : {}),
          sessionId: newSessionId(),
          sessionName: "",
          sessionCreatedAt: now,
          items: [],
          activeItemId: null,
        });
        resetWorkspace(hadShots);
        focusPrompt();
      },

      openSession: (id) => {
        const state = get();
        if (id === state.sessionId) return;
        const target = state.sessions.find((session) => session.id === id);
        if (!target) return;
        const rest = state.sessions.filter((session) => session.id !== id);
        set({
          sessions:
            state.items.length > 0
              ? saveSession(rest, liveSession(state, Date.now()))
              : rest,
          sessionId: target.id,
          sessionName: target.name,
          sessionCreatedAt: target.createdAt,
          items: target.items,
          activeItemId:
            target.activeItemId ?? target.items[target.items.length - 1]?.id ?? null,
        });
        // the reference still points at a shot of the session that just left
        useComposerStore.getState().setConditioning(null);
      },

      renameSession: (id, name) => {
        const clean = cleanName(name);
        set((state) =>
          id === state.sessionId
            ? { sessionName: clean }
            : {
                sessions: state.sessions.map((session) =>
                  session.id === id ? { ...session, name: clean } : session
                ),
              }
        );
      },

      deleteSession: (id) => {
        const state = get();
        if (id !== state.sessionId) {
          set({ sessions: state.sessions.filter((session) => session.id !== id) });
          return;
        }
        set({
          sessionId: newSessionId(),
          sessionName: "",
          sessionCreatedAt: Date.now(),
          items: [],
          activeItemId: null,
        });
        resetWorkspace(state.items.length > 0);
      },
    }),
    {
      name: "zethus-sessions",
      version: 1,
      storage: createJSONStorage(() => debouncedStorage()),
      // Only what can come back after a page load is written (lib/sessions.ts).
      partialize: (state): StoredStudio => toStored(state, state.sessions, Date.now()),
      merge: (persisted, current) => {
        const stored = readStored(persisted);
        const next: StudioStoreState = { ...current, sessions: stored.sessions };
        if (stored.live) {
          next.sessionId = stored.live.id;
          next.sessionName = stored.live.name;
          next.sessionCreatedAt = stored.live.createdAt;
          next.items = stored.live.items;
          next.activeItemId = stored.live.activeItemId;
        }
        return next;
      },
    }
  )
);
