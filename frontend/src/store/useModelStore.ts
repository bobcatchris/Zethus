import { create } from "zustand";
import type { ModelInfo, ModelsResponse } from "@/types/zethus";

// Decline HMR so store edits reload cleanly instead of leaving the React tree
// subscribed to a stale store instance (see useLayoutStore.ts).
if (import.meta.hot) {
  (import.meta.hot as { decline?: () => void }).decline?.();
}

/**
 * Dynamic model catalogue store.
 *
 * Fetches GET /api/v1/models (every .safetensors/.gguf under ckpts/, aux
 * assets excluded by the gateway) and owns the single source of truth for the
 * active checkpoint. Selecting a model here is what updates
 * GenerationParams.model_id app-wide — consumers subscribe to
 * `selectedModelId` instead of holding their own copy.
 */

export type ModelFetchStatus = "idle" | "loading" | "ready" | "error";

/** Raw family key (first ckpts/ path segment) -> marketing family label. */
const FAMILY_LABELS: Record<string, string> = {
  wan_2_2: "Wan 2.2",
  wan_2_1: "Wan 2.1",
  minimax_h3: "MiniMax H3",
  qwen_2_1: "Qwen Image 2.1",
  sulphur: "Sulphur",
  ltx_video: "LTX-Video",
};

/** Display order for known families; unknown families sort after, A-Z. */
export const FAMILY_ORDER = [
  "Wan 2.2",
  "Wan 2.1",
  "MiniMax H3",
  "LTX-Video 2.5",
  "LTX-Video 2.3",
  "LTX-Video",
  "Sulphur",
  "Qwen Image 2.1",
];

/**
 * Default checkpoint when the user has not picked one: the first model of the
 * first known generative family, so a text encoder or support asset is never
 * the pre-selected render target.
 */
function preferredDefault(models: ModelInfo[]): string | null {
  const generative = groupModels(models).find((g) => FAMILY_ORDER.includes(g.label));
  return generative?.models[0]?.model_id ?? models[0]?.model_id ?? null;
}

/** LTX ships one folder per version ("ltx_2_5") — fold it into the label. */
function ltxVersionOf(model: ModelInfo): string | null {
  const segment = model.relative_path.split("/").find((s) => /^ltx[_-]?2[_-]?\d/i.test(s));
  if (!segment) return null;
  const match = segment.match(/2[_-]?(\d)/i);
  if (!match) return null;
  const minor = match[1];
  return `2.${minor}`;
}

/** Human family label ("wan_2_2/ltx_video/ltx_2_5/..." -> "Wan 2.2" / "LTX-Video 2.5"). */
export function familyLabelOf(model: ModelInfo): string {
  const base = FAMILY_LABELS[model.family];
  if (base === undefined) {
    return model.family
      .replace(/[_-]+/g, " ")
      .replace(/\b\w/g, (c) => c.toUpperCase());
  }
  if (base === "LTX-Video") {
    const version = ltxVersionOf(model);
    if (version) return `LTX-Video ${version}`;
  }
  return base;
}

/** Quantization tag for chips ("bf16" shows as "BF16", others as-is). */
export function quantLabelOf(model: ModelInfo): string {
  return model.quant.toLowerCase() === "bf16" ? "BF16" : model.quant;
}

export interface ModelGroup {
  label: string;
  models: ModelInfo[];
}

/** Group a model list by display family, known families first. */
export function groupModels(models: ModelInfo[]): ModelGroup[] {
  const groups = new Map<string, ModelInfo[]>();
  for (const model of models) {
    const label = familyLabelOf(model);
    const bucket = groups.get(label);
    if (bucket) bucket.push(model);
    else groups.set(label, [model]);
  }
  return [...groups.entries()]
    .map(([label, list]) => ({
      label,
      models: [...list].sort((a, b) => a.model_id.localeCompare(b.model_id)),
    }))
    .sort((a, b) => {
      const ia = FAMILY_ORDER.indexOf(a.label);
      const ib = FAMILY_ORDER.indexOf(b.label);
      if (ia !== -1 && ib !== -1) return ia - ib;
      if (ia !== -1) return -1;
      if (ib !== -1) return 1;
      return a.label.localeCompare(b.label);
    });
}

interface ModelState {
  models: ModelInfo[];
  status: ModelFetchStatus;
  error: string | null;
  /** Absolute ckpts path from the gateway, shown in the empty state. */
  ckptsDir: string | null;
  selectedModelId: string | null;
  fetchModels: () => Promise<void>;
  selectModel: (modelId: string) => void;
}

export const useModelStore = create<ModelState>()((set, get) => ({
  models: [],
  status: "idle",
  error: null,
  ckptsDir: null,
  selectedModelId: null,

  fetchModels: async () => {
    set({ status: "loading", error: null });
    try {
      const res = await fetch("/api/v1/models");
      if (!res.ok) throw new Error(`gateway responded ${res.status}`);
      const data = (await res.json()) as ModelsResponse;
      const models = Array.isArray(data.models) ? data.models : [];
      const current = get().selectedModelId;
      const selectedModelId =
        current && models.some((m) => m.model_id === current)
          ? current
          : preferredDefault(models);
      set({
        models,
        status: "ready",
        error: null,
        ckptsDir: typeof data.ckpts_dir === "string" ? data.ckpts_dir : null,
        selectedModelId,
      });
    } catch (err) {
      set({
        status: "error",
        error: err instanceof Error ? err.message : "failed to reach the gateway",
      });
    }
  },

  selectModel: (modelId) => {
    if (get().models.some((m) => m.model_id === modelId)) {
      set({ selectedModelId: modelId });
    }
  },
}));
