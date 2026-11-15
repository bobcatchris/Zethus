import { create } from "zustand";
import {
  DEFAULT_OUTPAINT_MARGINS,
  clampOutpaintMargins,
  type GuideMode,
  type KreaPoseMode,
  type KreaRefMode,
  type OutpaintMargins,
} from "@/lib/conditioning";

// Decline HMR so store edits reload cleanly (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * The conditioning rack's contents (owner msg-010, Z-051; H3 slots Z-133): the clip's two ends, the control
 * clip's sampled frames, and - for a MiniMax H3 checkpoint - the shape and length the rack pins.
 *
 * Both ends are slots of their own. The first frame is normally the composer's conditioning still (a shot on
 * the stage, a dropped photo), so `startUrl` is only set when the director drops one *here*; `swap()` is the
 * move that matters in practice ("I had them the wrong way round"), and it exchanges the two without
 * re-reading either file. A slot is cleared on its own, and `clear()` empties the rack with the session.
 *
 * `shape` and `frames` are the rack's H3 choices, kept as the preset's own spelling so the request and the
 * chip cannot drift: `shape` is a `H3_SIZE_PRESETS` id and `frames` a count from the family's own envelope. Both are
 * null until the director picks one, and null means "whatever the inspector would have sent", so a rack that
 * was never touched changes nothing about a run.
 *
 * Kept in memory only: the slots hold pictures of files the user dropped in, and a stored data URL for 64
 * sampled frames would fill the browser's quota.
 */
export interface RackEnds {
  startUrl: string | null;
  endUrl: string | null;
}

interface RackState {
  /** First frame of the clip as a data URL. Null = the composer's conditioning slot is the first frame. */
  startUrl: string | null;
  /** Last frame of the clip, as a data URL (image_end). */
  endUrl: string | null;
  /** Control/source clip, sampled into stills by the browser. */
  guideFrames: string[];
  guideMode: GuideMode;
  /** The clip's name, for the panel ("dance.mp4"). */
  guideName: string;
  /** Pixel dimensions [width, height] of the control image/clip as read by the engine, for outpaint canvas sizing. */
  guideSourceSize: [number, number] | null;
  /** Spatial Outpainting enabled flag (default true). */
  outpaintEnabled: boolean;
  /** Spatial Outpainting mode: true = automatic Fit-to-Aspect (+ optional weights), false = Manual (%) margins. */
  outpaintFitAspect: boolean;
  /** Spatial Outpainting [top, bottom, left, right] margins (0-200; % in manual mode, padding weights in fit-aspect mode). */
  outpaintMargins: OutpaintMargins;
  /** True while the browser is sampling a clip. */
  sampling: boolean;
  /** H3 shape preset id ("832x480"), or null to leave the inspector's own shape alone. */
  shape: string | null;
  /** H3 frame count from the 17n + 5 lattice, or null to leave the inspector's own length alone. */
  frames: number | null;
  /** FastH3 reference pictures as data URLs, at most 9 (Z-668; the reference picker, not the control clip). */
  refImages: string[];
  /** The reference pictures' size as a percent of the output, 50 to 400; 100 is the handler's own default (Z-668). */
  refSize: number;
  /** Krea 2 Edit/Style reference images as data URLs (0 to 2). */
  kreaRefImages: string[];
  /** Krea 2 reference alignment mode: "KI" (edit/canvas keep) or "I" (style/ref fitted). */
  kreaRefMode: KreaRefMode;
  /** Krea 2 Pose Control image (source photo or OpenPose map). */
  kreaPoseImage: string | null;
  /** Krea 2 Pose extraction mode: "PV" (extract DWPose skeleton) or "V" (raw pose map). */
  kreaPoseMode: KreaPoseMode;
  setStart: (url: string | null) => void;
  setEnd: (url: string | null) => void;
  /** Exchange the two ends. Neither file is re-read; the slots just trade places. */
  swap: () => void;
  /** Clear one end ("start" or "end"), leaving the other alone. */
  clearEnd: (slot: "start" | "end") => void;
  setGuide: (frames: string[], name: string) => void;
  setGuideMode: (mode: GuideMode) => void;
  setGuideSourceSize: (size: [number, number] | null) => void;
  setOutpaintEnabled: (enabled: boolean) => void;
  setOutpaintFitAspect: (fitAspect: boolean) => void;
  setOutpaintMargins: (margins: OutpaintMargins) => void;
  setSampling: (on: boolean) => void;
  /** Pick an H3 shape by preset id; null clears the choice. */
  setShape: (id: string | null) => void;
  /** Pick an H3 length; null clears the choice. */
  setFrames: (frames: number | null) => void;
  setRefImages: (urls: string[]) => void;
  setRefSize: (size: number) => void;
  setKreaRefImages: (urls: string[]) => void;
  setKreaRefMode: (mode: KreaRefMode) => void;
  setKreaPoseImage: (url: string | null) => void;
  setKreaPoseMode: (mode: KreaPoseMode) => void;
  clear: () => void;
}

/**
 * The two ends after a swap, as a pure function so the rule can be probed without a store
 * (`tools/ops/probe_h3_rack.mjs`). Swapping an empty pair stays empty; swapping one filled slot moves it.
 */
export function swapEnds(ends: RackEnds): RackEnds {
  return { startUrl: ends.endUrl, endUrl: ends.startUrl };
}

/** One end cleared, the other untouched. */
export function clearEndOf(ends: RackEnds, slot: "start" | "end"): RackEnds {
  return slot === "start" ? { ...ends, startUrl: null } : { ...ends, endUrl: null };
}

export const useRackStore = create<RackState>()((set, get) => ({
  startUrl: null,
  endUrl: null,
  guideFrames: [],
  guideMode: "",
  guideName: "",
  guideSourceSize: null,
  outpaintEnabled: true,
  outpaintFitAspect: true,
  outpaintMargins: [...DEFAULT_OUTPAINT_MARGINS] as OutpaintMargins,
  sampling: false,
  shape: null,
  frames: null,
  refImages: [],
  refSize: 100,
  kreaRefImages: [],
  kreaRefMode: "KI",
  kreaPoseImage: null,
  kreaPoseMode: "PV",
  setStart: (startUrl) => set({ startUrl }),
  setEnd: (endUrl) => set({ endUrl }),
  swap: () => {
    const { startUrl, endUrl } = get();
    set(swapEnds({ startUrl, endUrl }));
  },
  clearEnd: (slot) => {
    const { startUrl, endUrl } = get();
    set(clearEndOf({ startUrl, endUrl }, slot));
  },
  setGuide: (guideFrames, guideName) => set({ guideFrames, guideName }),
  setGuideMode: (guideMode) => set({ guideMode }),
  setGuideSourceSize: (guideSourceSize) => set({ guideSourceSize }),
  setOutpaintEnabled: (outpaintEnabled) => set({ outpaintEnabled }),
  setOutpaintFitAspect: (outpaintFitAspect) => set({ outpaintFitAspect }),
  setOutpaintMargins: (margins) => set({ outpaintMargins: clampOutpaintMargins(margins) }),
  setSampling: (sampling) => set({ sampling }),
  setShape: (shape) => set({ shape }),
  setFrames: (frames) => set({ frames }),
  setRefImages: (refImages) => set({ refImages }),
  setRefSize: (refSize) => set({ refSize }),
  setKreaRefImages: (kreaRefImages) => set({ kreaRefImages }),
  setKreaRefMode: (kreaRefMode) => set({ kreaRefMode }),
  setKreaPoseImage: (kreaPoseImage) => set({ kreaPoseImage }),
  setKreaPoseMode: (kreaPoseMode) => set({ kreaPoseMode }),
  clear: () =>
    set({
      startUrl: null,
      endUrl: null,
      guideFrames: [],
      guideName: "",
      guideMode: "",
      guideSourceSize: null,
      outpaintEnabled: true,
      outpaintFitAspect: true,
      outpaintMargins: [...DEFAULT_OUTPAINT_MARGINS] as OutpaintMargins,
      sampling: false,
      shape: null,
      frames: null,
      refImages: [],
      refSize: 100,
      kreaRefImages: [],
      kreaRefMode: "KI",
      kreaPoseImage: null,
      kreaPoseMode: "PV",
    }),
}));
