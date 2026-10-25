import { create } from "zustand";
import type {
  CameraMotion,
  CanvasEdge,
  CanvasNode,
  MediaType,
} from "@/types/canvas";
import { ASPECT_RATIO_PRESETS } from "@/types/canvas";

// Store modules must never hot-swap in place: React Fast Refresh would keep
// the component tree on the old store instance while gesture handlers bind to
// the new one. Decline HMR forces a clean reload (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Spatial Canvas graph state.
 *
 * Nodes live in world coordinates (unaffected by pan/zoom); the viewport
 * transform is owned by `useCanvasTransform` inside the canvas component so
 * gesture churn never touches this store — `viewport` is the committed
 * source of truth the hook publishes to (and restores from).
 * `selectedNodeId` is the single selection source of truth for the whole
 * studio (Prompt Lab, library, inspector, ...).
 */

export interface ViewportState {
  x: number;
  y: number;
  zoom: number;
}

/** Required fields for addNode; everything else falls back to sane defaults. */
export type NodeDraft = Partial<CanvasNode> & Pick<CanvasNode, "type" | "x" | "y">;

/** Horizontal offset used when branching image -> video nodes. */
export const BRANCH_OFFSET_X = 420;

/** Default card footprint per media type (world units). */
export const NODE_DEFAULT_SIZE: Record<MediaType, { width: number; height: number }> = {
  image: { width: 300, height: 225 },
  video: { width: 320, height: 180 },
};

const DEFAULT_MODEL_ID = "krea2_noct_turbo";
const DEFAULT_ASPECT = ASPECT_RATIO_PRESETS[0]; // 16:9 — Landscape Cinema

function makeNodeId(prefix: string): string {
  if (typeof crypto !== "undefined" && "randomUUID" in crypto) {
    return `${prefix}_${crypto.randomUUID().slice(0, 8)}`;
  }
  return `${prefix}_${Date.now().toString(36)}_${Math.random().toString(36).slice(2, 8)}`;
}

function resolutionFor(aspectRatio: CanvasNode["aspectRatio"]): {
  width: number;
  height: number;
} {
  const preset =
    ASPECT_RATIO_PRESETS.find((p) => p.label === aspectRatio) ?? DEFAULT_ASPECT;
  return { width: preset.width, height: preset.height };
}

/**
 * Seed workspace: one reference image branching into three video children with
 * distinct camera motions. Gives the spatial graph a visible i2v structure on
 * first paint until real generation history lands.
 */
const SEED_NODES: CanvasNode[] = [
  {
    id: "node-ref-01",
    type: "image",
    x: 80,
    y: 260,
    width: 300,
    height: 225,
    title: "Reference Still",
    status: "completed",
    progressPct: 100,
    currentStep: 0,
    totalSteps: 0,
    stepTimeS: 0,
    prompt: "hero establishing still",
    seed: 42,
    aspectRatio: "4:3",
    resolution: { width: 1280, height: 854 },
    modelId: "krea2_noct_turbo",
    createdAt: Date.now() - 60000,
  },
  {
    id: "node-vid-01",
    type: "video",
    x: 560,
    y: 60,
    width: 320,
    height: 180,
    title: "Branch A - Push In",
    status: "completed",
    progressPct: 100,
    currentStep: 8,
    totalSteps: 8,
    stepTimeS: 3.1,
    prompt: "slow dolly toward the subject",
    seed: 1041,
    aspectRatio: "16:9",
    resolution: { width: 1280, height: 720 },
    modelId: "krea2_noct_turbo",
    cameraMotion: "zoom_in",
    sourceNodeId: "node-ref-01",
    createdAt: Date.now() - 45000,
  },
  {
    id: "node-vid-02",
    type: "video",
    x: 560,
    y: 300,
    width: 320,
    height: 180,
    title: "Branch B - Orbit",
    status: "generating",
    progressPct: 62,
    currentStep: 5,
    totalSteps: 8,
    stepTimeS: 3.4,
    prompt: "orbit around the tower at dusk",
    seed: 777,
    aspectRatio: "16:9",
    resolution: { width: 1280, height: 720 },
    modelId: "ltx2_25_22B_distilled",
    cameraMotion: "orbit_left",
    sourceNodeId: "node-ref-01",
    createdAt: Date.now() - 20000,
  },
  {
    id: "node-vid-03",
    type: "video",
    x: 560,
    y: 540,
    width: 320,
    height: 180,
    title: "Branch C - Pan Reveal",
    status: "idle",
    progressPct: 0,
    currentStep: 0,
    totalSteps: 8,
    stepTimeS: 0,
    prompt: "pan right across the skyline",
    seed: 2024,
    aspectRatio: "16:9",
    resolution: { width: 1280, height: 720 },
    modelId: "krea2_noct_turbo",
    cameraMotion: "pan_right",
    sourceNodeId: "node-ref-01",
    createdAt: Date.now() - 5000,
  },
];

const SEED_EDGES: CanvasEdge[] = [
  { id: "edge-01", sourceNodeId: "node-ref-01", targetNodeId: "node-vid-01", cameraMotion: "zoom_in" },
  { id: "edge-02", sourceNodeId: "node-ref-01", targetNodeId: "node-vid-02", cameraMotion: "orbit_left" },
  { id: "edge-03", sourceNodeId: "node-ref-01", targetNodeId: "node-vid-03", cameraMotion: "pan_right" },
];

export interface CanvasStoreState {
  nodes: CanvasNode[];
  edges: CanvasEdge[];
  selectedNodeId: string | null;
  /** Committed pan/zoom published by the canvas transform hook. */
  viewport: ViewportState;

  // Graph editing
  addNode: (draft: NodeDraft) => CanvasNode;
  updateNode: (id: string, patch: Partial<CanvasNode>) => void;
  removeNode: (id: string) => void;
  moveNode: (id: string, x: number, y: number) => void;
  connectNodes: (
    sourceId: string,
    targetId: string,
    cameraMotion?: CameraMotion
  ) => CanvasEdge | null;
  createImageToVideoBranch: (
    imageId: string,
    cameraMotion?: CameraMotion
  ) => CanvasNode | null;

  // Selection (aliases kept for the spatial canvas session's consumers)
  selectNode: (id: string | null) => void;
  setSelectedNodeId: (id: string | null) => void;
  clearSelection: () => void;
  getSelectedNode: () => CanvasNode | null;

  // Viewport
  setViewport: (viewport: ViewportState) => void;
  resetViewport: () => void;
}

export const useCanvasStore = create<CanvasStoreState>()((set, get) => ({
  nodes: SEED_NODES,
  edges: SEED_EDGES,
  selectedNodeId: null,
  viewport: { x: 0, y: 0, zoom: 1 },

  addNode: (draft) => {
    const aspectRatio = draft.aspectRatio ?? DEFAULT_ASPECT.label;
    const node: CanvasNode = {
      id: draft.id ?? makeNodeId(draft.type),
      type: draft.type,
      x: draft.x,
      y: draft.y,
      width: draft.width ?? NODE_DEFAULT_SIZE[draft.type].width,
      height: draft.height ?? NODE_DEFAULT_SIZE[draft.type].height,
      title: draft.title ?? (draft.type === "image" ? "Image" : "Video Shot"),
      status: draft.status ?? "idle",
      progressPct: draft.progressPct ?? 0,
      currentStep: draft.currentStep ?? 0,
      totalSteps: draft.totalSteps ?? 0,
      stepTimeS: draft.stepTimeS ?? 0,
      mediaUrl: draft.mediaUrl,
      previewUrl: draft.previewUrl,
      audioUrl: draft.audioUrl,
      prompt: draft.prompt ?? "",
      negativePrompt: draft.negativePrompt,
      seed: draft.seed ?? Math.floor(Math.random() * 2 ** 31),
      aspectRatio,
      resolution: draft.resolution ?? resolutionFor(aspectRatio),
      modelId: draft.modelId ?? DEFAULT_MODEL_ID,
      cameraMotion: draft.cameraMotion,
      sourceNodeId: draft.sourceNodeId,
      createdAt: draft.createdAt ?? Date.now(),
    };
    set((state) => ({ nodes: [...state.nodes, node] }));
    return node;
  },

  updateNode: (id, patch) =>
    set((state) => ({
      nodes: state.nodes.map((n) => (n.id === id ? { ...n, ...patch } : n)),
    })),

  removeNode: (id) =>
    set((state) => ({
      nodes: state.nodes.filter((n) => n.id !== id),
      edges: state.edges.filter(
        (e) => e.sourceNodeId !== id && e.targetNodeId !== id
      ),
      selectedNodeId: state.selectedNodeId === id ? null : state.selectedNodeId,
    })),

  moveNode: (id, x, y) =>
    set((state) => ({
      nodes: state.nodes.map((n) => (n.id === id ? { ...n, x, y } : n)),
    })),

  connectNodes: (sourceId, targetId, cameraMotion = "static") => {
    if (sourceId === targetId) return null;
    const state = get();
    if (
      !state.nodes.some((n) => n.id === sourceId) ||
      !state.nodes.some((n) => n.id === targetId)
    ) {
      return null;
    }
    const existing = state.edges.find(
      (e) => e.sourceNodeId === sourceId && e.targetNodeId === targetId
    );
    if (existing) {
      const updated: CanvasEdge = { ...existing, cameraMotion };
      set((s) => ({
        edges: s.edges.map((e) => (e.id === existing.id ? updated : e)),
      }));
      return updated;
    }
    const edge: CanvasEdge = {
      id: makeNodeId("edge"),
      sourceNodeId: sourceId,
      targetNodeId: targetId,
      cameraMotion,
    };
    set((s) => ({ edges: [...s.edges, edge] }));
    return edge;
  },

  /**
   * Image-to-video workflow: spawn a video node at
   * { x: image.x + 420, y: image.y }, link it with a directional edge, set
   * the source image as reference conditioning (sourceNodeId), and select
   * the new branch so follow-up edits (prompt apply, generate) target it.
   */
  createImageToVideoBranch: (imageId, cameraMotion = "static") => {
    const image = get().nodes.find((n) => n.id === imageId);
    if (!image || image.type !== "image") return null;

    const video = get().addNode({
      type: "video",
      x: image.x + BRANCH_OFFSET_X,
      y: image.y,
      title: `${image.title} — Motion`,
      prompt: image.prompt,
      negativePrompt: image.negativePrompt,
      aspectRatio: image.aspectRatio,
      resolution: image.resolution,
      cameraMotion,
      sourceNodeId: image.id,
    });
    get().connectNodes(image.id, video.id, cameraMotion);
    set({ selectedNodeId: video.id });
    return video;
  },

  selectNode: (id) => set({ selectedNodeId: id }),
  setSelectedNodeId: (id) => set({ selectedNodeId: id }),
  clearSelection: () => set({ selectedNodeId: null }),

  getSelectedNode: () => {
    const { nodes, selectedNodeId } = get();
    return nodes.find((n) => n.id === selectedNodeId) ?? null;
  },

  setViewport: (viewport) => set({ viewport }),
  resetViewport: () => set({ viewport: { x: 0, y: 0, zoom: 1 } }),
}));
