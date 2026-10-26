import { create } from "zustand";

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
 * highlights it, and the Composer morphs its primary action around it.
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
  /** What the job had to say about the optional features it was asked for. */
  notes?: string[];
  cameraMotion?: string;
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
  status: "idle" | "generating" | "completed" | "error";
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

interface StudioStoreState {
  items: StudioItem[];
  activeItemId: string | null;

  selectItem: (id: string) => void;
  /** Deselect (empty stage face) without dropping any item. */
  clearActive: () => void;
  addItem: (item: StudioItem) => void;
  removeItem: (id: string) => void;
  /** Patch one item (progress ticks, status flips, media landing). */
  updateItem: (id: string, patch: Partial<StudioItem>) => void;
  /**
   * Branch a fresh item off the active one (animate a still, continue a shot,
   * masked regeneration): inherits prompt and aspect, records the parent, and
   * selects the branch. Returns null when nothing is active.
   */
  createBranchFromActive: (
    type: StudioItemType,
    cameraMotion?: string
  ) => StudioItem | null;
}

export const useStudioStore = create<StudioStoreState>()((set, get) => ({
  items: [],
  activeItemId: null,

  selectItem: (id) => {
    if (get().items.some((item) => item.id === id)) {
      set({ activeItemId: id });
    }
  },

  clearActive: () => set({ activeItemId: null }),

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
    set((state) => ({
      items: state.items.map((item) =>
        item.id === id ? { ...item, ...patch } : item
      ),
    })),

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
}));
